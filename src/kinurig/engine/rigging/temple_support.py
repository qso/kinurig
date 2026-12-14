"""Keep a painted scalp behind the exposed temple on a compound head turn.

Measure the actual face and hair edges in Cubism. Move only the covered
portion of an already-keyed central back plate, never the ear or foreground.
"""

from __future__ import annotations

import asyncio
import itertools
import math
from tempfile import TemporaryDirectory

import numpy as np

from .compact_backing import compact_changes
from .flow_mesh import apply
from .mesh_fit import Trial, area, capture
from .part_controls import _base_meshes
from .strand_projection import _grid
from .turn_space import X, Y


def _backing(layers, follow, root, compact):
    from ..qa.rear_hair import _project, face_core

    active = [
        r
        for r in layers
        if r.get("id")
        and not r.get("reference")
        and not r.get("variant")
        and r.get("visible", True)
        and r.get("opacity", 1) > 0
    ]
    faces = [i for i, row in enumerate(active) if row.get("tags") == ["face"]]
    if len(faces) != 1:
        return None
    face = active[faces[0]]
    if not compact and follow["scalp"]["face_layer"] != face["id"]:
        return None
    region = face["rect"]
    if min(region["width"], region["height"]) < 16:
        return None
    core = face_core(_project(face, root, region) * 255)
    if core is None:
        return None
    mantles = {
        item["layer"]: name
        for name, item in follow.get("surfaces", {}).items()
        if item["role"] == "mantle"
    }
    choices = []
    for r in active[: faces[0]]:
        tags = set(r.get("tags", ()))
        if not {"hair", "back"} <= tags or tags & {"left", "right", "side"}:
            continue
        if not compact and r["id"] not in mantles:
            continue
        # Do not stretch a deliberately open hairstyle or a parted pair.
        if (_project(r, root, region)[core] * r.get("opacity", 1) >= 0.7).mean() >= 0.95:
            choices.append(r)
    if len(choices) != 1:
        return None
    rear = choices[0]
    if compact and rear["rect"]["height"] >= 1.2 * region["height"]:
        return None
    return face["id"], rear["id"], mantles.get(rear["id"])


def _edge(vertices, triangles, heights, sign):
    """Outermost intersection of the mesh with each horizontal scan line."""
    a, b = vertices[triangles.ravel()], vertices[np.roll(triangles, 1, axis=1).ravel()]
    result = []
    for y in heights:
        hit = (a[:, 1] <= y) != (b[:, 1] <= y)
        if not hit.any():
            raise ValueError("后发没有覆盖耳侧取样带")
        p, q = a[hit], b[hit]
        t = (y - p[:, 1]) / (q[:, 1] - p[:, 1])
        result.append(float(np.max(sign * (p[:, 0] + t * (q[:, 0] - p[:, 0])))))
    return np.asarray(result)


def _margin(data, pair, i, sign):
    face, hair = pair
    f, h = (data["xy"][m][i] for m in pair)
    heights = f[:, 1].max() - np.ptp(f[:, 1]) * np.linspace(0.54, 0.68, 6)
    difference = _edge(h, data["tri"][hair], heights, sign) - _edge(
        f, data["tri"][face], heights, sign
    )
    return float(np.quantile(difference, 0.25) / np.ptp(data["xy"][face][0, :, 0]))


def _ease(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def _cover(data, pair, axes, previous=None, *, room=None):
    compact = room is not None
    hair = pair[1]
    f, plate = (data["xy"][m][0] for m in pair)
    width = np.ptp(f[:, 0])
    extent = np.ptp(plate[:, 0])
    if min(width, extent, np.ptp(f[:, 1])) < 10:
        raise ValueError("后发或脸底范围过小")
    cx = (f[:, 0].min() + f[:, 0].max()) * 0.5
    depth = (f[:, 1].max() - plate[:, 1]) / np.ptp(f[:, 1])
    if compact:
        # Include the paint above the cheek that moves down on a nod.
        # Leave the crown and neckline intact even on a cropped underlayer.
        band = _ease((depth - 0.30) / 0.14) * _ease((0.89 - depth) / 0.14)
    else:
        band = _ease((depth - 0.035) / 0.4) * _ease((1.38 - depth) / 0.55)
    moves, plan = [], {}
    for sign in (-1, 1):
        sides = [x for x in axes[X] if x * sign > 0]
        if not sides:
            continue
        extreme = max(sides, key=abs)
        baseline = _margin(data, pair, 0, sign)
        if baseline < (0.0 if compact else 0.07):
            continue
        rest, loaded = _extreme_margins(data, pair, sign, extreme)
        worst = min(rest)
        # A close-fitting cap can lose its *entire* overlap even without long
        # moving locks. Require a neutral overlap, an actual loss on the turn,
        # and separate proof of restored pixels inside the old silhouette.
        if compact:
            if worst >= 0:
                continue
            goal = 0.10
        else:
            goal = min(0.142, 0.90 * baseline)
        prior = (previous or {}).get(str(sign))
        # An earlier static pass can be extended on an unchanged, measured
        # backing. Never assume that an unrelated mesh inherited that pass.
        matches = prior and abs(prior["after"] - worst) < 0.003
        if worst >= min(0.087, 0.68 * goal) and not matches:
            continue
        # Hard-limit compound loads are more severe than normal playback.
        # Reserve half the measured loss of overlap, capped by the original
        # side's paint. Reuse an existing correction instead of doubling it.
        response = max(0.0, worst - min(loaded))
        reserve = min(0.035, 0.20 * baseline, 0.50 * response)
        carried = prior.get("total", prior["peak"]) if matches else 0.0
        peak = min(0.17 - carried, goal + reserve - worst)
        if peak < 0.004:
            continue
        # Spread the shift across a short cap rather than pulling its rim.
        reach = 0.30 if compact else 0.50
        mask = band * _ease(((plate[:, 0] - cx) * sign / width + 0.01) / reach)
        bins = np.rint(mask * 14).astype(int)
        if not bins.any():
            continue
        plan[str(sign)] = {
            "neutral": round(baseline, 5),
            "before": round(worst, 5),
            "loaded_before": round(min(loaded), 5),
            "reserve": round(reserve, 5),
            "peak": round(peak, 5),
            "total": round(carried + peak, 5),
        }
        if compact:
            moves.extend(compact_changes(data, pair, axes, sign, mask, peak, room))
            continue
        for x in sides:
            # Smooth onset; no edit at frontal yaw. All pitch and physics
            # slices receive the same correction, including mixed extrema.
            t = x / extreme
            shift = peak * t * t
            ops = [
                {
                    "type": "translate",
                    "selection": {"indices": np.flatnonzero(bins == level).tolist()},
                    "delta": [round(float(sign * shift * width / extent * level / 14), 7), 0],
                }
                for level in range(1, 15)
                if (bins == level).any()
            ]
            for values in itertools.product(*([x] if a == X else v for a, v in axes.items())):
                moves.append(
                    {
                        "target": "mesh:" + hair,
                        "key": dict(zip(axes, values, strict=True)),
                        "operations": ops,
                    }
                )
    return moves, plan


def _sweep(axes, *, compact=False):
    xs, ys = sorted(axes[X]), sorted(axes[Y])
    sample_x = np.linspace(xs[0], xs[-1], 17)
    sample_y = np.linspace(ys[0], ys[-1], 7)
    if compact:
        return _grid(np.union1d(sample_x, xs), np.union1d(sample_y, ys))
    poses = _grid(sample_x, sample_y)
    for x, y in itertools.product(np.linspace(xs[0], xs[-1], 5), [ys[0], 0, ys[-1]]):
        for a, b, c, d in itertools.product((-1, 1), repeat=4):
            poses.append(
                {
                    X: x,
                    Y: y,
                    "ParamLocksCarry": a,
                    "ParamLocksTrail": b,
                    "ParamLocksFork": c,
                    "ParamLocksTips": d,
                    "ParamLocksFloat": c,
                    "ParamLocksFlex": d,
                }
            )
    return poses


def _extreme_margins(data, pair, sign, extreme):
    rest, loaded = [], []
    for i, p in enumerate(data["poses"]):
        if p[X] == extreme:
            (rest if len(p) == 2 else loaded).append(_margin(data, pair, i, sign))
    return rest, loaded or rest


def _verify(initial, final, pair, plan):
    face, hair = pair
    a, b = initial["xy"][hair], final["xy"][hair]
    tri = initial["tri"][hair]
    if not np.array_equal(tri, final["tri"][hair]):
        raise ValueError("后发网格拓扑变化")
    before, after = area(a, tri), area(b, tri)
    flips = (after * before[0] < 0) & (before * before[0] >= 0) & (abs(before[0]) >= 0.5)
    change = np.linalg.norm(b - a, axis=-1)
    faces = initial["xy"][face]
    low = a[0, :, 1] < faces[0, :, 1].max() - np.ptp(faces[0, :, 1]) * 1.4
    neutral = max(float(change[0].max()), float(np.max(abs(faces - final["xy"][face]))))
    tip = float(change[:, low].max(initial=0))
    safe = (
        not flips.any()
        and neutral < 0.025
        and tip < 0.08
        and change.max() < 0.19 * np.ptp(faces[0, :, 0])
    )
    for key, row in plan.items():
        sign = int(key)
        angle = max(p[X] * sign for p in final["poses"])
        margins, loaded = _extreme_margins(final, pair, sign, angle * sign)
        row["after"] = round(min(margins), 5)
        row["loaded_after"] = round(min(loaded), 5)
        safe &= row["after"] >= max(0.035, row["before"] + 0.25 * row["peak"])
        safe &= row["loaded_after"] >= max(0.0, row["loaded_before"] + 0.25 * row["peak"])
    return {
        "accepted": bool(safe),
        "samples": len(b),
        "new_folds": int(flips.any(1).sum()),
        "neutral_or_face_px": round(neutral, 5),
        "lower_hair_px": round(tip, 5),
    }


async def _fit(session, layers, follow, root):
    compact = follow.get("scalp", {}).get("status") != "anchored"
    layers_pair = _backing(layers, follow, root, compact)
    if not layers_pair:
        return {"applied": False, "reason": "no_unambiguous_plate"}, []
    face_id, hair_id, mantle = layers_pair
    meshes = await _base_meshes(session)
    face = meshes[face_id]["target"].removeprefix("mesh:")
    hair = mantle or meshes[hair_id]["target"].removeprefix("mesh:")
    pair = (face, hair)
    axes = (await session.call("workspace_inspect", {"target": "mesh:" + hair}))[0]["axes"]
    if (
        not {X, Y} <= axes.keys()
        or (compact and axes.keys() != {X, Y})
        or (
            compact
            and any(
                max(axes[axis]) != -min(axes[axis]) or max(axes[axis]) > limit
                for axis, limit in ((X, 45), (Y, 30))
            )
        )
        or any(min(axes[k]) >= 0 or max(axes[k]) <= 0 for k in (X, Y))
        or axes.keys() - {X, Y, "ParamLocksTips", "ParamLocksFork"}
        or any(0 not in v for v in axes.values())
        or math.prod(map(len, axes.values())) > 512
    ):
        return {"applied": False, "reason": "unsupported_axes"}, []
    info = {"applied": False, "face": face, "plate": hair, "compact": compact}
    with TemporaryDirectory(prefix="scalp-fit-") as tmp:
        trial = Trial(session, tmp)
        original = await trial.export("before")
        sweep = _sweep(axes, compact=compact)
        initial = await asyncio.to_thread(capture, original, pair, poses=sweep)
        prior = follow.get("temples") or {}
        reuse = (
            prior.get("applied")
            and prior.get("face") == face
            and prior.get("plate") == hair
            and prior.get("verification", {}).get("accepted")
        )
        room = None
        if compact:
            from ..qa.temple_contact import compare_contact, observe_contact

            before = await asyncio.to_thread(observe_contact, original, hair)
            if max(before.sizes) < 18 or not before.room:
                return dict(info, reason="no_observed_gap"), []
            room = before.room
        # One retry is allowed for raster spill *only*, always on the original.
        for attempt in range(2):
            moves, plan = _cover(
                initial, pair, axes, prior.get("sides") if reuse else None, room=room
            )
            if not moves:
                return dict(info, reason="no_adjustment"), []
            edits = [
                {"operation": "rig_deform", "request": {"changes": moves[i : i + 54]}}
                for i in range(0, len(moves), 54)
            ]
            candidate = await trial.export(f"edge-{attempt}", edits=edits)
            final = await asyncio.to_thread(capture, candidate, pair, poses=sweep)
            info.update(sides=plan, verification=_verify(initial, final, pair, plan))
            if not info["verification"]["accepted"]:
                return dict(info, reason="geometry_not_improved"), []
            if compact:
                after = await asyncio.to_thread(observe_contact, candidate)
                check = compare_contact(before, after)
                info["contact"] = check
                if not check["accepted"]:
                    if attempt or not check["gap_improved"]:
                        return dict(info, reason="contact_not_improved"), []
                    info["first_outward_px"] = check["outward_px"]
                    inset = (check["outward_px"] - 1) / before.scale
                    room = {key: np.maximum(0, value - inset) for key, value in room.items()}
                    continue
            return dict(info, changes=len(moves)), edits


async def fit(session, layers, follow, root):
    from playwright.async_api import Error as PlayerError

    try:
        report, edits = await _fit(session, layers, follow, root)
    except (PlayerError, ValueError, RuntimeError, KeyError, OSError) as exc:
        return {"applied": False, "reason": str(exc)[:350]}
    if edits and report["verification"]["accepted"]:
        await apply(session, edits, "按实际鬓角遮挡保留转头时的后发底画")
        report["applied"] = True
    return report
