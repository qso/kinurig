"""Measure how much lateral motion the stock head and body already impart to long locks."""

import asyncio
import statistics
import tempfile

import numpy as np

from .mesh_fit import Trial, capture


async def measure_origin(session, layers, rear, params):
    """Project a representative horizontal turn into the active rig's pixel space.

    Locks share one attachment point even if their paintings have different
    bounds. Compensate excess forward travel on the common carry axis. Its
    nominal peak at this drive is 0.5, so both ends of an axis need twice
    the correction. A small counter-swing leaves the hair behind the head.
    """
    face = next(
        (
            r["rect"]
            for r in layers
            if r.get("tags") == ["face"]
            and not r.get("reference")
            and not r.get("variant")
            and r.get("visible", True)
        ),
        None,
    )
    span = max((r["height"] for _, r, _ in rear.values()), default=0)
    if not face or span < 1.2 * face["height"] or not span:
        return {"offset_px": 0, "status": "short_or_unanchored"}
    targets = [m for m, r, role in rear.values() if role == "mantle" and r["height"] >= 0.72 * span]
    if not targets:
        targets = [m for m, r, _ in rear.values() if r["height"] == span]
    vector = {
        "ParamAngleX": 29.4,
        "ParamBodyAngleX": 5.35,
        "ParamBodyAngleZ": 1.27,
        "ParamSkelWeight": 0.092,
    }
    poses = [{}]
    for sign in (1, -1):
        poses.append(
            {
                k: min(params[k]["max"], max(params[k]["min"], sign * v))
                for k, v in vector.items()
                if k in params
            }
        )
    with tempfile.TemporaryDirectory(prefix="rear-origin-") as tmp:
        probe = await Trial(session, tmp).export("scalp")
        data = await asyncio.to_thread(capture, probe, targets, poses=poses)
    drifts = {}
    for name, vertices in data["xy"].items():
        # Cubism model space has positive Y up. Exclude wisps below the crown.
        y = vertices[0, :, 1]
        if len(y) and np.ptp(y) > 0:
            root = y >= y.max() - 0.16 * np.ptp(y)
            drifts[name] = float((vertices[1, root, 0] - vertices[2, root, 0]).mean() / 2)
    if not drifts:
        return {"offset_px": 0, "status": "no_root"}
    drift = statistics.median(drifts.values())
    width = face["width"]
    offset = min(0.212 * width, 0.052 * span, max(0.0, 2 * (drift + 0.022 * width)))
    return {
        "status": "measured",
        "axis": "ParamLocksCarry",
        "poses": poses,
        "roots_px": drifts,
        "drift_px": drift,
        "offset_px": offset,
        "face_width": width,
        "length": span,
    }
