"""Anchor the upper portion of long rear hair to skull motion, not to an inertial channel."""

from __future__ import annotations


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
