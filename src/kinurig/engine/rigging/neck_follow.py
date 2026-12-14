"""Cervical shear on the generated neck carrier, measured in the artwork's frame."""

from __future__ import annotations

import itertools
import math

import numpy as np
from PIL import Image

_X = "ParamAngleX"


def profile(layer, folder):
    """Measure the shaft, and the row at which it broadens into the shoulders."""
    with Image.open(folder / layer["image"]["path"]) as image:
        alpha = np.asarray(image.convert("RGBA"))[..., 3] > 140
    yy, xx = np.nonzero(alpha)
    if len(xx) < 20 or np.ptp(yy) < 10 or np.ptp(xx) < 4:
        return None
    widths = np.count_nonzero(alpha[yy.min() : yy.max() + 1], axis=1)
    n = len(widths)
    stem = float(np.median(widths[round(n * 0.24) : round(n * 0.55)]))
    if stem < 3:
        return None
    step = max(2, round(n * 0.04))
    broad = np.convolve(widths > 1.38 * stem, np.ones(step, dtype=int), "valid")
    flare = next((i / n for i in np.flatnonzero(broad == step) if i >= n / 2), 1.0)
    # The same material may come with a tight crop or a large clavicle plate.
    # Distances are fractions of the actual painted shaft, not the file canvas.
    return {
        "shaft_fraction": round(float(stem / (np.ptp(xx) + 1)), 5),
        "flare": round(float(flare), 5),
    }


def _shape(angle, shaft_fraction, flare):
    # Cubism carriers interpolate between three rows. Keep all Y coordinates
    # constant: rotating the whole plate would lift one corner of the clavicle.
    top = min(0.083, shaft_fraction * 0.16) * math.sin(math.radians(angle)) / math.sin(math.pi / 4)
    middle = top * max(0.0, (flare - 0.5) / flare) ** 1.4
    return [
        {
            "type": "translate",
            "selection": {"rect": [-0.1, lo, 1.1, hi]},
            "delta": [round(shift, 7), 0],
        }
        for lo, hi, shift in ((-0.1, 0.22, top), (0.26, 0.74, middle))
        if abs(shift) > 1.0e-7
    ]


async def complete(session, record, layer, folder):
    """Fill every angle slice, including the keys introduced by other bindings."""
    from .mesh_fit import edit

    if not record or not (geometry := profile(layer, folder)):
        return
    target = record["warp"]
    row, _ = await session.call("workspace_inspect", {"target": target})
    axes = row["axes"]
    if _X not in axes or not all(0 in a for a in axes.values()):
        return
    if any(t != _X and not t.startswith("modifier:NeckFollow:") for t in axes):
        return
    # This is a private, unanimated zero-magnitude swing created in this build.
    # Discard provisional keys only on this node, never on an artist's warp.
    changes = []
    for values in itertools.product(*axes.values()):
        key = dict(zip(axes, values, strict=True))
        if key[_X]:
            changes.append(
                {"target": target, "key": key, "operations": _shape(key[_X], **geometry)}
            )
    if not changes:
        return
    reset = {"op": "reset", "target": target, "to": "default", "all_keys": True}
    await session.write("keyform_apply", {"changes": [reset]})
    await edit(session, changes, "颈部跟随下颌，肩线保持在躯干上")
    record.update(mode="shaft", geometry=geometry, yaw_keys=axes[_X], slices=len(changes))
