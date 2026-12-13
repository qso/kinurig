"""Native ear attachments. Fit the mount in posed space, then animate the free end."""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import math
import re
from tempfile import TemporaryDirectory

import numpy as np

from .flow_mesh import apply
from .follow_through import _chain, _driver
from .material_motion import _axis, _edit, _inputs, _links
from .mesh_fit import Trial, capture, changes_for, relative_deltas
from .part_controls import _base_meshes

_YAW, _PITCH = "ParamAngleX", "ParamAngleY"
_HOOK = "ParamEarHook"
# Leave headroom beyond a held head tilt for acceleration on a sudden reversal.
_HOOK_RANGE = 42


async def _geometry(session, mesh):
    return (
        await session.call(
            "workspace_call",
            {"target": "mesh:" + mesh, "section": "vertices", "limit": 4096},
            operation="mesh_get_topology",
        )
    )[0]


def _ear_side(row):
    tags = set(row.get("tags", []))
    choices = tags & {"left", "right"}
    return next(iter(choices)) if len(choices) == 1 else None


def _lateral(layer, ear, control, material):
    """Exclude crowns, hair clips, studs, vertical ribbons and pinned ornaments."""
    r, e = layer["rect"], ear["rect"]
    span = max(e["width"], e["height"])
    if not span or r["width"] < max(0.8 * r["height"], span * 0.65):
        return False
    # Side tags pair the layers. The painted direction, including mirrored
    # layouts, determines which edge is attached.
    direction = 1 if r["left"] + r["width"] / 2 > e["left"] + e["width"] / 2 else -1
    if direction > 0:
        offset = r["left"] - e["left"] - e["width"]
    else:
        offset = e["left"] - r["left"] - r["width"]
    if not -0.75 * span <= offset <= 0.28 * span:
        return False
    if not e["top"] - 0.35 * span <= r["top"] <= e["top"] + e["height"]:
        return False
    description = " ".join(
        str(s)
        for s in (
            layer.get("group"),
            layer.get("name"),
            control.get("label"),
            *layer.get("tags", []),
        )
    )
    named = bool(
        re.search(
            r"羽|翼|翅|(?<![a-z])(?:ear)?(?:wing|feather|plume)s?(?![a-z])",
            description,
            re.IGNORECASE,
        )
    )
    return direction if material == "ear_wing" or named else 0


def _candidates(layers, controls, surfaces, meshes):
    ears = {}
    for row in layers:
        tags = set(row.get("tags", []))
        if (
            "ear" in tags
            and not tags & {"accessory", "pendant", "headwear"}
            and not row.get("reference")
            and row.get("id") in meshes
        ):
            ears.setdefault(_ear_side(row), []).append(row)
    parts = {c["layer"]: c for c in controls}
    for row in layers:
        k = row.get("id")
        if k not in parts or k not in meshes or row.get("reference"):
            continue
        part = parts[k]
        parent = meshes[k].get("parentId", "")
        if not parent.startswith("Warp_Swing_") or not part.get("parameter"):
            continue
        mesh = meshes[k]["target"].removeprefix("mesh:")
        tags = set(row.get("tags", []))
        material = surfaces.get(mesh, {}).get("material")
        side = _ear_side(row)
        support = None
        direction = 0
        if "ear" in tags and material == "chain":
            axis = _HOOK
        elif (
            "headwear" in tags
            and side
            and len(ears.get(side, [])) == 1
            and part.get("profile") != "pinned"
            and material not in {"rigid", "chain"}
            and (direction := _lateral(row, ears[side][0], part, material))
        ):
            support = meshes[ears[side][0]["id"]]["target"].removeprefix("mesh:")
            axis = "ParamPinna" + hashlib.sha256(k.encode()).hexdigest()[:10]
        else:
            continue
        yield {
            "mesh": mesh,
            "layer": k,
            "manual": part["parameter"],
            "warp": "warp:" + parent,
            "axis": axis,
            "ear": support,
            "side": direction,
        }


def _basis(local, world):
    # Normalized UV -> actual native pixels, including nested cages and rest roll.
    a = local - local.mean(0)
    b = world - world.mean(0)
    basis, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
    if rank != 2 or np.linalg.cond(basis) > 1e4:
        raise ValueError("耳饰网格缺少二维支撑")
    return basis


def _rotation(pivot, aspect, degrees):
    return [
        {"type": "scale", "factors": [1 / aspect, 1], "pivot": pivot},
        {"type": "rotate", "degrees": degrees, "pivot": pivot},
        {"type": "scale", "factors": [aspect, 1], "pivot": pivot},
    ]


def _drop(item, xy, local, cage):
    mask = local[:, 1] <= local[:, 1].min() + 0.08 * np.ptp(local[:, 1])
    top = local[mask]
    pivot = ((top.min(0) + top.max(0)) / 2).tolist()
    # A broad alpha box can contain transparent padding or sparse vertices.
    # Use the axes of the compiled mesh and of its *parent*, never alpha bounds.
    w, h = np.linalg.norm(_basis(local, xy), axis=1)
    aspect = float(h / w * cage[0] / cage[1])
    changes = []
    # Small angular steps avoid chord shortening on linearly interpolated keys.
    # Compose manual + physics as one rotation, not two additive shears.
    for manual, swing in itertools.product((-1, 0, 1), np.linspace(-1, 1, 9)):
        if not manual and not swing:
            continue
        key = {item["manual"]: manual, _HOOK: float(swing)}
        changes.append(
            {
                "target": item["warp"],
                "key": key,
                "operations": _rotation(pivot, aspect, manual * 16 + float(swing) * _HOOK_RANGE),
            }
        )
    return changes, {
        "pivot": pivot,
        "ratio": aspect,
        "axis": _HOOK,
        "root_vertices": np.flatnonzero(mask).tolist(),
        "travel_deg": _HOOK_RANGE,
    }


def _plume(item, frames, local, poses):
    """Solve the X/Y/lag lattice in one pass, preserving the painted root offset."""
    mesh, sign = item["mesh"], item["side"]
    wing, ear = frames[mesh], frames[item["ear"]]
    lateral = sign * wing[0, :, 0]
    band = lateral <= lateral.min() + 0.13 * np.ptp(lateral)
    origin = wing[:, band].mean(1)
    near = int(np.argmin(np.linalg.norm(ear[0] - origin[0], axis=1)))
    anchor = ear[:, near]
    displacement = (anchor - anchor[0]) - (origin - origin[0])
    pivot = local[band].mean(0)
    max_yaw = max(abs(p.get(_YAW, 0)) for p in poses)
    axis = item["axis"]
    changes = []
    indices = np.arange(len(local))
    for i, pose in enumerate(poses):
        if not pose:
            continue
        yaw = pose[_YAW] * sign / max_yaw
        depth = 1 - 0.15 * max(0.0, yaw) ** 2 + 0.025 * max(0.0, -yaw)
        inv = np.linalg.inv(_basis(local, wing[i]))
        radial = wing[i] - origin[i]
        # Feather shafts flex progressively. Use distance down the fan so short
        # coverts next to the ear travel less than the longest primaries.
        length = np.linalg.norm(radial, axis=1)
        reach = np.clip(length / length.max(), 0, 1)
        for flutter in (-1, 0, 1):
            if not flutter and not any(pose.values()):
                continue
            angle = -math.radians(11) * flutter * (0.46 + 0.54 * reach)
            c, s = np.cos(angle), np.sin(angle)
            x, y = radial.T
            bent = np.column_stack([depth * (c * x - s * y), s * x + c * y])
            desired = bent - bent[band].mean(0) + origin[i] + displacement[i]
            delta = relative_deltas(local, indices, (desired - wing[i]) @ inv)
            if delta is None:
                raise ValueError(f"{mesh} 耳翼空间退化")
            changes.extend(changes_for(mesh, {**pose, axis: flutter}, indices, delta))
    return changes, {
        "ear": item["ear"],
        "axis": axis,
        "pivot": pivot.tolist(),
        "ear_vertex": near,
        "root_vertices": indices[band].tolist(),
        "poses": len(poses) - 1,
        "initial_slip_px": round(float(np.linalg.norm(displacement, axis=1).max()), 3),
    }


async def _physics(session, items, stack, params):
    groups = {e["config"]["id"]: e for e in stack if e["type"] == "physics"}
    targets = {i["mesh"] for i in items}
    for e in stack:
        if (
            e["type"] != "swing"
            or not e["config"]["targets"]
            or not set(e["config"]["targets"]) <= targets
        ):
            continue
        for n in range(len(e["config"]["motions"])):
            wave = groups.get("Wave" + e["config"]["id"] + str(n))
            if wave and any(o["scale"] for o in wave["config"]["outputs"]):
                for output in wave["config"]["outputs"]:
                    output["scale"] = 0.0
                await _edit(session, wave, wave["config"])
    bound = set()
    for item in items:
        axis = item["axis"]
        if axis in bound:
            continue
        bound.add(axis)
        if axis == _HOOK:
            title = "耳垂 · 重力悬挂"
            spec = [
                ("ParamAngleZ", "angle", 68),
                (_YAW, "x", 19),
                ("ParamBodyAngleX", "x", 7),
                ("ParamBodyAngleZ", "angle", 4),
                (_PITCH, "x", -2),
            ]
            # Cubism angular output is in radians. Match the head's full
            # range to the 24 degree normalized gravity input at rest.
            tilt = params.get("ParamAngleZ", {}).get("max", 30)
            roll_weight = next(
                (
                    r["weight"]
                    for r in _inputs(spec, params)
                    if r["type"] == "angle" and r["parameter"] == "ParamAngleZ"
                ),
                68,
            )
            gain = -tilt / (_HOOK_RANGE * math.radians(24) * roll_weight / 100)
            links, travel, vertex = _links([9, 8], 0.83, 0.88, 1.14), 7, 1
        else:
            title = "耳羽 · 翼尖随动 " + item["layer"]
            side = item["side"]
            spec = [
                (_PITCH, "x", side * 48),
                (_YAW, "x", 29),
                ("ParamBodyAngleX", "x", 8),
                ("ParamAngleZ", "angle", 15),
            ]
            links, gain, travel, vertex = _links([7, 6, 5], 0.82, 0.86, 1.16), 1.58, 11, 2
        inputs = _inputs(spec, params)
        outputs = [_driver(axis, vertex, gain)]
        key = axis.removeprefix("Param")
        if key in groups:
            row = groups[key]
            cfg = row["config"]
            cfg.update(inputs=inputs, segments=links, outputs=outputs, name=title)
            cfg["normalization"]["position"].update(min=-travel, max=travel)
            await _edit(session, row, cfg)
        else:
            await _chain(session, item["mesh"], key, title, inputs, links, outputs, travel)


async def bind(session, layers, controls, materials, params):
    if not {_YAW, _PITCH} <= params.keys():
        return {}
    mounts = await _base_meshes(session)
    items = list(_candidates(layers, controls, materials["surfaces"], mounts))
    if not items:
        return {}
    stack = (await session.call("modifier", {}, op="stack"))[0]["entries"]
    resets, grids = [], {}
    active = []
    for item in items:
        if item["ear"]:
            obj = (await session.call("workspace_inspect", {"target": "mesh:" + item["mesh"]}))[0]
            axes = obj["axes"]
            if set(axes) != {_YAW, _PITCH} or not all(0 in a and len(a) > 1 for a in axes.values()):
                continue
            grids[item["mesh"]] = [
                dict(zip((_YAW, _PITCH), p, strict=True))
                for p in itertools.product(axes[_YAW], axes[_PITCH])
            ]
        # Leave the compiler's direct yaw/pitch projection intact. Replacing
        # these keys before measuring them shifts the root a second time.
        warp_axes = (await session.call("workspace_inspect", {"target": item["warp"]}))[0]["axes"]
        if (
            item["manual"] not in warp_axes
            or len(set(warp_axes) | ({_HOOK} if not item["ear"] else set())) > 3
        ):
            grids.pop(item["mesh"], None)
            continue
        item["base"] = dict.fromkeys(warp_axes, 0)
        resets.append(item["warp"])
        active.append(item)
    if not active:
        return {}
    await session.write(
        "keyform_apply",
        {
            "changes": [
                {"op": "reset", "target": t, "to": "default", "all_keys": True} for t in resets
            ]
        },
    )
    poses = [{}]
    for grid in grids.values():
        for pose in grid:
            if pose not in poses:
                poses.append(pose)
    targets = {s for i in active for s in (i["mesh"], i["ear"]) if s}
    with TemporaryDirectory(prefix="ear-fit-") as folder:
        moc = await Trial(session, folder).export("rest")
        sample = await asyncio.to_thread(capture, moc, sorted(targets), poses=poses)
    changes, seeds, edits, created = [], [], [], set()
    report = {}
    neutral_keys, neutral_edits = [], []
    for item in active:
        mesh = item["mesh"]
        geom = await _geometry(session, mesh)
        local = np.asarray([p[1:3] for p in geom["items"]], dtype=float)
        cage = (
            await session.call(
                "workspace_call",
                {"target": item["warp"], "detail": "points"},
                operation="warp_get_controls",
            )
        )[0]
        span = np.ptp([[p["x"], p["y"]] for p in cage["controls"] if p["kind"] == "anchor"], axis=0)
        axis = item["axis"]
        if not item["ear"] and axis not in params and axis not in created:
            title = "耳钩 · 绕耳垂转动"
            edits.append(
                {
                    "operation": "parameter_create",
                    "request": {
                        "parameter_id": axis,
                        "name": title,
                        "min": -1,
                        "max": 1,
                        "default": 0,
                    },
                }
            )
            created.add(axis)
        base = item["base"]
        if item["ear"]:
            target = "mesh:" + mesh
            keys = [{}] + grids[mesh]
            frames = {
                m: sample["xy"][m][[poses.index(p) for p in keys]] for m in (mesh, item["ear"])
            }
            part, stats = _plume(item, frames, local, keys)
            # The compiler can interpolate a neighbouring slice into the
            # central key when adding a third axis. Anchor the two central
            # slices and manual cage controls in one transaction, after the
            # rest of the X/Y lattice exists.
            for sign in (-1, 1):
                key = {_YAW: 0, _PITCH: 0, axis: sign}
                neutral_keys.append((target, key))
                neutral_edits.extend(c for c in part if c["key"] == key)
            for manual in (-1, 1):
                neutral_keys.append((item["warp"], {**base, item["manual"]: manual}))
                neutral_edits.append(
                    {
                        "target": item["warp"],
                        "key": {**base, item["manual"]: manual},
                        "operations": [
                            {"type": "rotate", "pivot": stats["pivot"], "degrees": manual * 7}
                        ],
                    }
                )
            # Register a full neutral slice on both sides before editing any
            # yaw/pitch keys. A partial third-axis seed can inherit a neighbour.
            await _axis(
                session,
                axis,
                "耳羽 · " + item["layer"],
                [
                    {
                        "target": target,
                        "value": v,
                        "operations": [{"type": "translate", "delta": [0.0, 0.0]}],
                    }
                    for v in (-1, 1)
                ],
            )
        else:
            target = item["warp"]
            part, stats = _drop(item, sample["xy"][mesh][0], local, span)
            zero = {**base, axis: 0}
            for change in part:
                change["key"] = {**zero, **change["key"]}
            seeds.append({"op": "seed", "key": zero, "target": target})
        changes.extend(part)
        report[mesh] = dict(stats, manual=item["manual"])
    for start in range(0, len(seeds), 80):
        edits.append(
            {"operation": "keyform_apply", "request": {"changes": seeds[start : start + 80]}}
        )
    for j in range(0, len(changes), 88):
        edits.append({"operation": "rig_deform", "request": {"changes": changes[j : j + 88]}})
    for j in range(0, len(edits), 5):
        await apply(session, edits[j : j + 5], "耳部挂点 · 联合校准")
    if neutral_keys:
        await apply(
            session,
            [
                {
                    "operation": "keyform_apply",
                    "request": {
                        "changes": [
                            {"op": "reset", "target": target, "key": key, "to": "default"}
                            for target, key in neutral_keys
                        ]
                    },
                },
                *[
                    {"operation": "rig_deform", "request": {"changes": neutral_edits[i : i + 80]}}
                    for i in range(0, len(neutral_edits), 80)
                ],
            ],
            "耳羽中位与手动挂点 · 联合校准",
        )
    await _physics(session, active, stack, params)
    return report
