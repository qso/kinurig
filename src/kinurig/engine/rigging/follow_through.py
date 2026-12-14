"""Material-specific follow-through authored on native controls and local warp cages."""

import hashlib
import itertools
import math

from .material_motion import _edit, _inputs, _links
from .part_controls import _base_meshes
from .vertical_motion import author_lift, bind_vertical


def _driver(axis, vertex, gain, *, weight=100):
    return {
        "parameter": axis,
        "vertex": vertex,
        "scale": abs(gain),
        "reflect": gain < 0,
        "weight": weight,
    }


# The seam on an overlapping pleat tolerates less relative travel than
# a loose train. Both still inherit the motion of the waistband.
_SEAM_TRAVEL = 0.14


async def _chain(session, mesh, key, name, inputs, links, outputs, travel=19):
    await session.write(
        "modifier",
        {
            "type": "physics",
            "targets": [{"kind": "mesh", "id": mesh}],
            "config": {
                "id": key,
                "name": name,
                "inputs": inputs,
                "segments": links,
                "outputs": outputs,
                "normalization": {
                    k: {"min": -limit, "default": 0, "max": limit}
                    for k, limit in [("position", travel), ("angle", 24)]
                },
            },
        },
        op="add",
    )


def _pull(params):
    return _inputs(
        [
            ("ParamAngleX", "angle", 44),
            ("ParamBodyAngleX", "angle", 29),
            ("ParamAngleZ", "angle", 16),
            ("ParamBodyAngleZ", "angle", 8),
            ("ParamBreath", "x", 3),
        ],
        params,
    )


def _inertia(params):
    return _inputs(
        [
            ("ParamAngleX", "x", 35),
            ("ParamBodyAngleX", "x", 12),
            ("ParamAngleY", "x", 6),
            ("ParamAngleZ", "angle", 27),
            ("ParamBodyAngleZ", "angle", 16),
            ("ParamBreath", "x", 4),
        ],
        params,
    )


def train_response(params):
    """A long free skirt has two distinct responses to the same body turn.

    Give the middle a small counter-motion while the waist accelerates.
    Propagate the turn down the longer chain. Driving the hem with the
    same lateral impulse causes its tip to get ahead of the middle.
    """
    if not {"ParamAngleX", "ParamBodyAngleX"} <= params.keys():
        return (_pull(params), -2.15), (_inertia(params), -0.82)
    # One input per axis in the editor. Use head rotation for the carried
    # angle, and lateral torso movement for the independent counter-motion.
    middle = _inputs(
        [
            ("ParamAngleX", "angle", 65.335),
            ("ParamAngleZ", "angle", 14.32),
            ("ParamBodyAngleZ", "angle", 7.16),
            ("ParamBreath", "x", 2.685),
            ("ParamBodyAngleX", "x", -10.5),
        ],
        params,
    )
    return (middle, -2.41), (_pull(params), -0.96)


def _segments(count, mobility):
    return _links([11] * count, mobility, 0.87, 0.92)


def arm_chain(anchors, side, params):
    """Propagate elbow and wrist on one measured multi-link spring.

    A lateral turn carries both hands across the screen. A rise in the
    shoulders tends to separate them. Limb rotation channels are mirrored in
    FK space, hence the sign change on the outputs as well as the pitch input.
    """
    sign = 1 if side == "LEFT" else -1
    key = side[0]
    inputs = _inputs(
        [
            ("ParamAngleX", "x", 29),
            ("ParamAngleY", "x", 23 * sign),
            ("ParamBodyAngleX", "angle", -3),
            ("ParamBodyAngleY", "x", 4 * sign),
            ("ParamAngleZ", "angle", 34),
            ("ParamBodyAngleZ", "angle", 4),
            ("ParamBreath", "angle", 3),
        ],
        params,
    )
    # A short wrist responds earlier than a long free section. Bound the
    # ratio so unusually cropped fingers cannot collapse the terminal link.
    points = anchors["anchors_px"]
    lengths = [math.dist(a, b) for a, b in itertools.pairwise(points)]
    mean = max(sum(lengths[:2]) * 0.5, 0.001)
    radii = [12.8 * min(1.14, max(0.85, (n / mean) ** 0.56)) for n in lengths[:2]]
    radii.append(12.8 * min(0.93, max(0.72, (lengths[2] / mean) ** 0.39)))
    links = _links([round(n, 3) for n in radii], 0.922, 0.83, 0.84)
    # Blend into the FK channels so gesture clips keep control of the pose.
    outputs = [
        _driver("ParamArm" + key + "A", 1, 56 * sign, weight=12),
        _driver("ParamArm" + key + "B", 2, 119 * sign, weight=16),
        _driver("ParamHand" + key, 3, 96 * sign, weight=30),
    ]
    return inputs, links, [o for o in outputs if o["parameter"] in params]


def shoulder_chain(side, params):
    """Transfer torso yaw to the shoulder without amplifying the wrist or nod.

    A linked arm already inherits the body transform through FK. The proximal
    spring supplies the remaining swing; the distal spring uses head inertia.
    Keep a single writer per axis and leave room for explicit gesture poses.
    """
    axis = f"ParamArm{side[0]}A"
    if axis not in params or "ParamBodyAngleX" not in params:
        return None
    sign = 1 if side == "LEFT" else -1
    inputs = _inputs(
        [
            ("ParamAngleX", "x", 18),
            ("ParamAngleY", "x", 15 * sign),
            ("ParamBodyAngleX", "angle", -55),
            ("ParamBodyAngleY", "x", 3 * sign),
            ("ParamAngleZ", "angle", 5),
            ("ParamBodyAngleZ", "angle", 2),
            ("ParamBreath", "angle", 2),
        ],
        params,
    )
    return inputs, _links([12.5], 0.87, 0.98, 0.87), [_driver(axis, 1, 85 * sign, weight=12)]


async def _arms(session, skeleton, params):
    # Preserve the low-gain fallback for rigs painted as a single limb.
    shoulder = []
    distal = []
    owner = None
    articulated = []
    for side, sign in (("LEFT", 1), ("RIGHT", -1)):
        anchors = skeleton.get("registered_arm_anchors", {}).get(side.lower())
        if not anchors:
            continue
        bones = {b["role"]: b for b in skeleton.get("bones", []) if b["side"] == side}
        if not all(bones.get(r) for r in ("UPPER_ARM", "FOREARM", "HAND")):
            continue
        if anchors["mesh"] not in bones["UPPER_ARM"]["drawables"]:
            continue
        if anchors.get("segments"):
            inputs, links, outputs = arm_chain(anchors, side, params)
            suffix = "左" if sign > 0 else "右"
            if proximal := shoulder_chain(side, params):
                await _chain(
                    session,
                    anchors["mesh"],
                    "ShoulderFollow" + side[0],
                    f"手臂 · {suffix}侧肩部",
                    *proximal,
                    travel=15,
                )
                articulated.extend(proximal[2])
                proximal_axis = proximal[2][0]["parameter"]
                outputs = [o for o in outputs if o["parameter"] != proximal_axis]
            if inputs and outputs:
                await _chain(
                    session,
                    anchors["mesh"],
                    "ArmFollow" + side[0],
                    f"手臂 · {suffix}侧肘腕",
                    inputs,
                    links,
                    outputs,
                    15,
                )
                articulated.extend(outputs)
            continue
        owner = anchors["mesh"]
        for axis, stage, gain, weight in [
            ("ParamArm" + side[0] + "A", 1, -160, 6),
            ("ParamArm" + side[0] + "B", 2, 150, 7),
            ("ParamHand" + side[0], 3, 170, 7),
        ]:
            if axis in params:
                group = shoulder if stage == 1 else distal
                group.append(_driver(axis, stage, gain * sign, weight=weight))
    if shoulder:
        await _chain(
            session,
            owner,
            "ShoulderFollow",
            "肩部 · 重心转移",
            _pull(params),
            _links([12], 0.83, 0.87, 0.92),
            shoulder,
        )
    if distal:
        await _chain(
            session,
            owner,
            "LimbFollow",
            "肘腕 · 连续跟随",
            _inertia(params),
            _links([12, 12, 10], 0.83, 0.87, 0.92),
            distal,
            16,
        )
    return shoulder + distal + articulated


def _turn_drop(warp, pivot, ratio, sign, angle):
    gain = 1 + 0.46 * (1 - math.cos(math.radians(angle)))
    return {
        "target": warp,
        "value": sign,
        "operations": [
            {"type": "scale", "factors": [1 / ratio, 1], "pivot": pivot},
            {"type": "rotate", "degrees": sign * angle, "pivot": pivot},
            {"type": "scale", "factors": [ratio * gain, gain], "pivot": pivot},
        ],
    }


def _shift(warp, sign, dx, dy, *, uniform=False):
    pivot = [0.5, 0.0]
    if uniform:
        ops = [{"type": "translate", "delta": [sign * dx, sign * dy]}]
    elif dx:
        # Rotate a compressed cage and restore its width, producing a near
        # shear while preserving the cross section of narrow, painted locks.
        ratio = min(0.32, 0.22 / max(0.1, abs(dx)))
        angle = -math.asin(dx * ratio) * sign
        cosine = math.cos(angle)
        ops = [
            {"type": "scale", "factors": [ratio, 1], "pivot": pivot},
            {"type": "rotate", "degrees": math.degrees(angle), "pivot": pivot},
            {"type": "scale", "factors": [1 / (ratio * cosine), 1 / cosine], "pivot": pivot},
        ]
    else:
        ops = [{"type": "scale", "factors": [1, 1 + sign * dy], "pivot": pivot}]
    return {"target": warp, "value": sign, "operations": ops}


def _band(target, sign, start, stop, gain, *, up=False, curvature=0.0):
    """Sample the same deflection curve at root, middle and tip of each cut.

    Linear interpolation of the endpoints alone acts like a stiff ruler,
    even when the endpoints have different delays. Apply the departure
    from the secant in the middle row of the cage. A child cut starts at
    its position on the parent's curve, not at the scalp.
    """

    def curve(t):
        return t * (1 - curvature * (1 - t))

    x, y = (0, gain) if up else (gain, 0)
    base, end = curve(start), curve(stop)
    bend = _shift(target, sign, x * (end - base), y * (end - base))
    if base:
        offset = _shift(target, sign, x * base, y * base, uniform=True)
        bend["operations"] = offset["operations"] + bend["operations"]
    if curvature:
        mid = curve((start + stop) / 2) - (base + end) / 2
        bend["operations"].append(
            {
                "type": "translate",
                "selection": {"rect": [-0.1, 0.26, 1.1, 0.74]},
                "delta": [sign * x * mid, sign * y * mid],
            }
        )
    return bend


async def _cages(session, items, kind):
    # Movement in a normalized cage must be scaled by the painted length,
    # not by the width of the export rectangle.
    for layer, (mesh, _, _) in items.items():
        key = hashlib.sha256(layer.encode()).hexdigest()[:10]
        await session.write(
            "swing",
            {
                "id": kind + key,
                "name": ("横向传递" if kind == "Follow" else "纵向起落") + " · " + layer,
                "targets": [mesh],
                "fulcrum": "top",
                "kind": "lateral",
                "segments": 1,
                "magnitude": 0.0,
                "physics_enabled": False,
            },
            op="put",
        )
    mounted = await _base_meshes(session)
    return {layer: "warp:" + mounted[layer]["parentId"] for layer in items}


async def bind_follow_through(
    session, layers, controls, params, skeleton, materials, asset_dir, *, planning=None
):
    """Extend a generated dancer rig once, after shoulder and cloth simulation setup."""
    if not {"ParamAngleX", "ParamAngleY"} <= params.keys():
        return {}
    meshes = await _base_meshes(session)
    parts = {c["layer"]: c for c in controls}
    flow = materials["rear_flow"]
    surfaces = materials["surfaces"]
    stack = (await session.call("modifier", {}, op="stack"))[0]["entries"]
    groups = {
        e["config"]["id"]: e for e in stack if e["type"] == "physics" and e.get("effective_enabled")
    }
    hem = {
        m
        for e in stack
        if e["type"] == "simulation" and e["config"]["id"] == "Hem"
        for m in e["config"]["targets"]
    }
    rear = {}
    skirts = {}
    report = {}
    for row in layers:
        k = row.get("id")
        if k not in meshes:
            continue
        obj = meshes[k]
        mesh = obj["target"].removeprefix("mesh:")
        parent = obj.get("parentId", "")
        material = surfaces.get(mesh, {}).get("material")
        if not parent.startswith("Warp_Swing_"):
            continue
        if k in flow and material == "hair":
            rear[k] = (mesh, row["rect"], flow[k]["role"])
        if mesh in hem and material == "fabric":
            skirts[k] = (mesh, row["rect"], "train")
        if parts.get(k, {}).get("profile") == "petal" and material == "ruffle":
            skirts[k] = (mesh, row["rect"], "pleat")
    for key, e in groups.items():
        cfg = e["config"]
        if key in {"HairFlowMotion", "DrapeLiftMotion"} and rear:
            for o in cfg["outputs"]:
                o.update(scale=0.52)
        elif key.startswith("HemLag") and skirts:
            cfg["outputs"][0]["scale"] = 0.74
        elif key == "PendantArcMotion":
            cfg["outputs"][0]["scale"] = 3.45
            cfg["segments"] = _links([12], 0.81, 0.88, 1.16)
        elif key.startswith("SilkTipLag"):
            cfg["outputs"][0]["scale"] = 1.47
            cfg["segments"] = _links([5, 6, 6, 6, 7], 0.86, 0.87, 0.94)
        else:
            continue
        await _edit(session, e, cfg)
    report["arm_outputs"] = await _arms(session, skeleton, params)
    if not rear and not skirts:
        return report
    # A neutral swing owns an axis of its own. Two additional shapes per
    # cage keep the exported parameter grids within three axes.
    long_skirts = {k: v for k, v in skirts.items() if v[2] == "train"}
    pleats = {k: v for k, v in skirts.items() if v[2] == "pleat"}
    from .flow_mesh import author_terminals, paired_axes

    mobile = {
        mesh: {"layer": k, "role": role} for k, (mesh, _, role) in {**rear, **long_skirts}.items()
    }
    report["mesh_flow"] = await author_terminals(session, layers, mobile, planning)
    from .scalp import attachment, lateral_ops, release_profile

    scalp = report["scalp"] = attachment(layers, rear)
    release = release_profile(scalp)
    if release:
        scalp["release"] = release
    mounts = await _cages(session, {**rear, **skirts}, "Follow")
    vertical = await _cages(session, {**rear, **long_skirts}, "Rise") if rear or long_skirts else {}
    labels = {}
    for section, items in [("Locks", rear), ("Skirt", long_skirts), ("Pleat", pleats)]:
        if not items:
            continue
        hair = section == "Locks"
        short = section == "Pleat"
        long = max(r["height"] for _, r, _ in items.values())
        top = min(r["top"] for _, r, _ in items.values())
        lead = []
        trail = []
        lift = []
        for k, (mesh, r, role) in items.items():
            warp = mounts[k]
            span = long if hair else r["height"]
            length = r["height"] / span
            base = max(0, min(0.89, (r["top"] - top) / span)) if hair else 0
            end = min(1, base + length)
            width = span / r["width"]
            gain = 0.106 if hair else 0.16 if not short else -0.108
            if hair and role != "mantle":
                gain *= 0.93
            # The second mode reaches the tip later. A slit panel can roll
            # more tightly than a continuous, overlapping front pleat.
            curve = 1.23 if hair else 0.50 if not short else 0.21
            rooted = hair and scalp["status"] == "anchored"
            for sign in (-1, 1):
                if rooted:
                    for mode, a, b in ((lead, sign, 0), (trail, 0, sign)):
                        ops = lateral_ops(scalp, (base, end), r["width"], a, b)
                        mode.append({"target": warp, "value": sign, "operations": ops})
                else:
                    lead.append(_band(warp, sign, base, end, gain * width, curvature=curve))
                if not short and not rooted:
                    spread = 0.091 if hair else gain * 0.52
                    trail.append(
                        _band(
                            warp, sign, base, end, spread * width, curvature=2.12 if hair else 1.0
                        )
                    )
                amount = 0.059 if hair else 0.112 if not short else 0.036
                lift.append(_band(vertical.get(k, warp), sign, base, end, amount / length, up=True))
            labels[mesh] = {
                "layer": k,
                "role": role,
                "depth": [base, end],
                "lift_amount": amount,
                **({"root_depth": scalp["root_depth"]} if rooted else {"bend_curvature": curve}),
                "lift_span": length,
                "warp": warp,
                "vertical": vertical.get(k, warp),
            }
        prefix = "Param" + section
        a, b, c = prefix + "Carry", prefix + "Trail", prefix + "Float"
        name = {"Locks": "后发", "Skirt": "后裙", "Pleat": "前裙"}[section]
        secondary = (c, name + " · 起落", lift) if short else (b, name + " · 末段", trail)
        await paired_axes(session, (a, name + " · 中段", lead), secondary, params)
        if not short:
            await author_lift(
                session, name, prefix, lift, [labels[m] for m, _, _ in items.values()], params
            )
        main = next(iter(items.values()))[0]
        # Reduce momentum progressively so a long train settles after
        # release. The light locks retain more motion at the first joint.
        # Give the main panel the larger stroke. The four-link chain only
        # supplies the delayed bend, so release does not produce a second sweep.
        if section == "Skirt":
            (carrier, carry), (lower, lower_gain) = train_response(params)
        elif hair and release:
            # An unsigned breathing axis gives an asymmetric bias to
            # horizontal springs. Keep breathing on its original controls.
            centered = {k: v for k, v in params.items() if k != "ParamBreath"}
            carrier, carry = _pull(centered), -release["carry_scale"]
            lower, lower_gain = _inertia(centered), release["bend_scale"]
        else:
            carrier = _pull(params)
            carry = -1.93 if hair else round(-2.26 * _SEAM_TRAVEL, 5)
            lower, lower_gain = _inertia(params), 1.23
        mobility = 0.885 if hair else 0.835 if short else 0.83
        glide = _links([9.2], 0.893, 0.87, 0.92) if hair else _segments(1, mobility)
        roll, joint, travel = _segments(4, mobility), 3 if hair else 4, 19
        if hair and release:
            glide = _links([release["carry_radius"]], 0.943, 0.86, 0.91)
            # The individual tip chain supplies the last delay. Reading
            # a third delayed joint here would duplicate that delay.
            roll = _links([release["bend_radius"]] * 2, 0.922, 0.87, 0.91)
            joint, travel = 2, 12
        await _chain(
            session,
            main,
            section + "Glide",
            name + " · 转向",
            carrier,
            glide,
            [_driver(a, 1, carry)],
        )
        if trail:
            await _chain(
                session,
                main,
                section + "Roll",
                name + " · 传递",
                lower,
                roll,
                [_driver(b, joint, lower_gain)],
                travel,
            )
        if hair:
            inputs = _inputs(
                [
                    ("ParamAngleY", "x", -48),
                    ("ParamBodyAngleY", "angle", 18),
                    ("ParamBodyLean", "x", -18),
                    ("ParamSkelCrouch", "x", 16),
                ],
                params,
            )
            await _chain(
                session,
                main,
                section + "Buoyancy",
                name + " · 纵向",
                inputs,
                _segments(3, mobility),
                [_driver(c, 3, 3.45)],
                17,
            )
        else:
            inputs = _inputs(
                [
                    ("ParamAngleY", "angle", 54),
                    ("ParamBodyAngleY", "angle", 28),
                    ("ParamBodyLean", "x", -12),
                    ("ParamSkelCrouch", "x", -6),
                ],
                params,
            )
            await _chain(
                session,
                main,
                section + "Buoyancy",
                name + " · 纵向",
                inputs,
                _segments(1, mobility),
                [_driver(c, 1, round(1.93 * _SEAM_TRAVEL, 5) if short else 1.93)],
            )
    report["vertical"] = await bind_vertical(session, labels, params)
    report["surfaces"] = labels
    return report
