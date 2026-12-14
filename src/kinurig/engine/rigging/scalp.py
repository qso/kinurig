"""Anchor the upper portion of long rear hair to skull motion, not to an inertial channel."""

from __future__ import annotations

import math


def release_profile(scalp):
    """Choose a lateral period from the free length in face-width units.

    The same displacement on a very long lock has a longer lever. Increase
    its travel time but trim the input gain. A crop or 2x rescale of the
    same artwork must not change these values.
    """
    if scalp.get("status") != "anchored" or scalp.get("face_width", 0) <= 0:
        return None
    reach = scalp["length"] * (1 - scalp["root_depth"]) / scalp["face_width"]
    radius = min(23.0, max(17.0, 20.0 * math.sqrt(reach / 4)))
    return {
        "free_span_faces": round(reach, 4),
        "carry_radius": round(radius, 3),
        "bend_radius": round(0.72 * radius, 3),
        "carry_scale": round(0.92 * 20 / radius, 5),
        "bend_scale": round(0.52 * 20 / radius, 5),
        "local_gain": 1.24,
    }


def soften_inherited(chain):
    """Keep the original row controls as a light, distributed flex.

    Small inherited links can be shorter than one lateral input step.
    They reverse almost instantly under a sharp change of direction.
    The common long-hair carrier supplies the gross movement. Keep all
    inherited output indices, including selections on non-uniform chains.
    """
    links, outputs = chain.get("segments", []), chain.get("outputs", [])
    position = (chain.get("normalization") or {}).get("position")
    if not links or not outputs or not position or position.get("default", 0) != 0:
        return False
    if not any(i.get("parameter") == "ParamAngleX" for i in chain.get("inputs", [])):
        return False
    travel = min(6.0, position["max"], -position["min"])
    if travel <= 0:
        return False
    position.update(min=-travel, max=travel)
    for link in links:
        link.update(
            length=max(link["length"], 1.5 * travel),
            mobility=0.85,
            delay=0.87,
            acceleration=0.94,
        )
    for output in outputs:
        output["scale"] = round(output["scale"] * 0.063, 6)
    return True


def attachment(layers, rear):
    """Use the full group's depth even for a child cut that begins below the ear."""
    faces = [
        r
        for r in layers
        if r.get("tags") == ["face"]
        and not r.get("reference")
        and not r.get("variant")
        and r.get("visible", True)
    ]
    span = max((r["height"] for _, r, _ in rear.values()), default=0)
    if len(faces) != 1 or not span:
        return {"status": "unanchored"}
    face = faces[0]["rect"]
    top = min(r["top"] for _, r, _ in rear.values())
    # Short bobs and pieces starting below the jaw have no long common cap.
    ear = face["top"] + 0.75 * face["height"]
    if (
        span < 1.2 * face["height"]
        or top >= ear
        or not any(role == "mantle" and r["top"] < ear for _, r, role in rear.values())
    ):
        return {"status": "short_or_unanchored"}
    return {
        "status": "anchored",
        "face_layer": faces[0]["id"],
        "face_width": face["width"],
        "length": span,
        "root_depth": min(0.245, max(0.065, (ear - top) / span)),
        "top": top,
        "carry": 0.096,
        "trail": 0.083,
    }


def lateral_ops(plan, depth, width, carry, trail):
    """Displace the three cage rows independently in the same global length units.

    The first mode carries the mass. The second bends in the opposite direction
    near the top, then follows the delayed tip. No additional whole-lock offset:
    the native head hierarchy already provides the root's translation and yaw.
    """
    hold = plan["root_depth"]
    start, end = depth
    rows = ((start, -0.1, 0.24), ((start + end) / 2, 0.26, 0.74), (end, 0.76, 1.1))
    ops = []
    for z, lo, hi in rows:
        q = max(0.0, (z - hold) / (1 - hold))
        lead = carry * plan["carry"] * q * (0.33 + 0.67 * q)
        lag = trail * plan["trail"] * q * (-0.55 + 1.55 * q)
        shift = (lead + lag) * plan["length"] / width
        if abs(shift) > 1.0e-6:
            ops.append(
                {
                    "type": "translate",
                    "selection": {"rect": [-0.1, lo, 1.1, hi]},
                    "delta": [shift, 0],
                }
            )
    return ops
