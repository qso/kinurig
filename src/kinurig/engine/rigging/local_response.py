"""Secondary motion in a local material frame, below the shared body and hair motion."""

import hashlib

import numpy as np

from ..artprep.motion_plan import read_alpha, surface_plan
from .follow_through import _cages, _chain, _driver
from .material_motion import _inputs, _links


def _field(target, sign, horizontal, vertical, spread=0.0, slope=0.0, *, middle=0.24):
    """The first control row stays sewn to its parent.

    The outer controls of a bifurcated hem may travel different distances.
    The two variable axes are carried by an unsimulated warp, since the
    cloth solver can discard direct vertex keys on its pinned triangles.
    """
    ops = []
    for i, factor in [(1, middle), (2, 1.0)]:
        low, high = (0.26, 0.74) if i == 1 else (0.74, 1.1)
        bands = (
            [(-0.1, 1.1, 0)]
            if not (spread or slope)
            else [(-0.1, 0.26, -1), (0.26, 0.74, 0), (0.74, 1.1, 1)]
        )
        for left, right, edge in bands:
            x, y = horizontal + edge * spread, vertical + edge * slope
            ops.append(
                {
                    "type": "translate",
                    "selection": {"rect": [left, low, right, high]},
                    "delta": [float(sign * x * factor), float(sign * y * factor)],
                }
            )
    return {"target": target, "value": sign, "operations": ops}


def _response(plan, rect, depth, *, pleat_span=0.0):
    role = plan["role"]
    hair = role in ("curl", "lock", "mantle")
    mantle = role == "mantle"
    pleat = role == "pleat"
    length, width = rect["height"], rect["width"]
    blade = plan["slenderness"]
    # Width-weighted length affects phase. Distinguish broad sheet, long
    # ribbon and curled offshoots, even when the exporter names all 'hair'.
    reach = depth[1] - depth[0]
    weight = (0.27 + 0.57 * blade) if mantle else 1.0
    if pleat:
        # Use the hanging length relative to its siblings and the occupied
        # area of the fabric. Adjacent long pleats share a broad beat, while
        # a short folded bow should respond sooner and carry less lift.
        drop = length / max(length, pleat_span)
        fill = np.clip(plan.get("ink_fill", 1.0 - blade), 0.0, 1.0)
        mass = 0.042 + 0.174 * drop + 0.114 * fill + 0.099 * (1.0 - blade)
        weight = (0.59 + 0.41 * drop) * (0.9 + 0.14 * blade)
    else:
        mass = 0.63 * reach + 0.37 * (1 - blade) if hair else 0.82 - 0.41 * blade
    lateral = (0.073 if mantle else 0.041 if hair else 0.092 if pleat else 0.064) * weight
    vertical = (0.013 if hair else 0.072 if pleat else 0.044) * weight
    fan = plan["fan"]
    # Detached skirt wings should open gently, with differential lift. A
    # continuous hem without a painted slit only bends about the centre.
    wing = not hair and fan and fan["confidence"] == "stable"
    split = (0.044 if wing else 0.0) * length / width
    lean = np.clip((plan["tip_x"] - plan["root_x"]) * width / length, -0.5, 0.5)
    lateral_x = min(0.23, lateral * length / width)
    return {
        "horizontal": [
            lateral_x,
            float(-lean * lateral * 0.6),
            min(0.080, split),
            0.012 if wing else 0,
        ],
        "vertical": [0, vertical, 0, 0.019 if wing else 0],
        "mass": round(float(mass), 5),
        "middle": 0.21 if mantle else 0.13 if hair else 0.118 if pleat else 0.10,
    }


async def _key_pairs(session, entries):
    """Build both modes in one edit, including the four mixed extrema.

    Keep the pre-existing neutral swing key explicit. Omitting it may place
    the keys on a non-neutral slice of the compiled parameter grid.
    """
    from .flow_mesh import apply

    def edit(op, **request):
        return {"operation": op, "request": request}

    for start in range(0, len(entries), 4):
        ops, seeds, changes = [], [], []
        for warp, info, label in entries[start : start + 4]:
            a, b = info["sway"], info["lift"]
            data = (await session.call("workspace_inspect", {"target": warp}))[0]
            zero = {axis: 0 for axis in data["axes"]}
            for key, title in ((a, "横摆"), (b, "起伏")):
                name = f"{label} · {title} {info['layer']}"
                ops.append(
                    edit("parameter_create", parameter_id=key, name=name, min=-1, max=1, default=0)
                )
            seeds.append({"op": "seed", "target": warp, "key": {**zero, a: 0, b: 0}})
            profile = info["profile"]
            for x in (-1, 0, 1):
                for y in (-1, 0, 1):
                    if x == y == 0:
                        continue
                    combined = [
                        x * h + y * v
                        for h, v in zip(profile["horizontal"], profile["vertical"], strict=True)
                    ]
                    frame = _field(warp, 1, *combined, middle=profile["middle"])
                    changes.append(
                        {
                            "target": warp,
                            "key": {**zero, a: x, b: y},
                            "operations": frame["operations"],
                        }
                    )
        ops.extend([edit("keyform_apply", changes=seeds), edit("rig_deform", changes=changes)])
        await apply(session, ops, "分件横摆和起伏 · 组合关键形")


async def bind_local_response(
    session, layers, surfaces, params, folder, *, guides=None, release=None
):
    """Assign a lagged pair of local modes per mobile leaf. Length and painted area drive timing."""
    if not (surfaces and "ParamAngleX" in params and "ParamAngleY" in params):
        return {}
    rows = {r["id"]: r for r in layers if r.get("id")}
    pleat_span = max(
        (rows[e["layer"]]["rect"]["height"] for e in surfaces.values() if e["role"] == "pleat"),
        default=0.0,
    )
    report, mounts = {}, {}
    for mesh, entry in surfaces.items():
        key, role = entry["layer"], entry["role"]
        row = rows[key]
        if role not in ("curl", "lock", "mantle", "train", "pleat"):
            continue
        if min(row["rect"]["width"], row["rect"]["height"]) < 8:
            continue
        guide = (guides or {}).get(key)
        if not guide:
            guide = surface_plan(row, read_alpha(row, folder), role)
        if not guide:
            continue
        suffix = hashlib.sha256(key.encode()).hexdigest()[:10]
        plan = _response(guide, row["rect"], entry["depth"], pleat_span=pleat_span)
        mounts[key] = (mesh, row["rect"], role)
        report[mesh] = {
            "layer": key,
            "guide": guide,
            "profile": plan,
            "sway": "ParamLeafTurn" + suffix,
            "lift": "ParamLeafRise" + suffix,
        }
    if not mounts:
        return {}
    warps = await _cages(session, mounts, "Leaf")
    labels = {"mantle": "发帘", "lock": "长发", "curl": "卷发", "pleat": "裙褶", "train": "裙摆"}
    await _key_pairs(
        session, [(warps[r["layer"]], r, labels[r["guide"]["role"]]) for r in report.values()]
    )
    for mesh, info in report.items():
        key, guide, plan = info["layer"], info["guide"], info["profile"]
        warp = warps[key]
        role, mass = guide["role"], plan["mass"]
        a, b = info["sway"], info["lift"]
        label = labels[role]
        suffix = a.removeprefix("ParamLeafTurn")
        inputs = _inputs(
            [
                ("ParamAngleX", "x", 46),
                ("ParamBodyAngleX", "x", 16),
                ("ParamAngleZ", "angle", 26),
                ("ParamBodyAngleZ", "angle", 12),
            ],
            params,
        )
        # A transport delay depends on both length and mobility. Use one
        # cohesive pulse and let the shorter free ends reverse sooner.
        # Subdivide the same physical reach: abrupt reversals should travel
        # along a long train before the terminal particle changes direction.
        count = 3 if mass < 0.39 else 4 if mass < 0.69 else 5
        size = (22 + 35 * mass) / count
        lengths = [round(size * (1.15 - 0.3 * i / (count - 1)), 4) for i in range(count)]
        # The five-link horizontal response of a long train has a slow
        # return when each segment loses too much momentum. The vertical
        # response is a separate mode, independent of this calibration.
        mobility = 0.758 if role == "train" else 0.79 if role == "pleat" else 0.86 + 0.022 * mass
        lateral = 0.785 if role == "train" and count == 5 else mobility
        turning = _links(lengths, lateral, 0.85, 1.02 - 0.12 * mass)
        # The free end counter-swings as the parent changes direction.
        # A short front panel returns early and remains close to its neighbour.
        turn = -2.05 if role != "pleat" else -2.13
        if release and role in {"mantle", "lock", "curl"}:
            turn *= release["local_gain"]
        rise = 1.20 if role == "pleat" else -1.0
        await _chain(
            session,
            mesh,
            "LeafTurn" + suffix,
            label + " · 惯性 " + key,
            inputs,
            turning,
            [_driver(a, count, turn)],
            16,
        )
        body_weight = 23 if role in {"curl", "lock", "mantle"} else 48
        lift = _inputs(
            [("ParamAngleY", "x", 100 - body_weight), ("ParamBodyAngleY", "x", body_weight)], params
        )
        rising = _links(lengths, mobility, 0.85, 1.02 - 0.12 * mass)
        await _chain(
            session,
            mesh,
            "LeafRise" + suffix,
            label + " · 余波 " + key,
            lift,
            rising,
            [_driver(b, count, rise)],
            10.2,
        )
        info.update(
            warp=warp,
            segments=count,
            turn_gain=turn,
            lift_gain=rise,
            lateral_mobility=lateral,
            vertical_mobility=mobility,
        )
    return report
