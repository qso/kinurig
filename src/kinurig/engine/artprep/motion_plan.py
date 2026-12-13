"""Plan motion in painted coordinates, before the editor adds a mesh margin.

A gap in the final triangles can be very different from a gap in the ink.
Measure material connected below each candidate junction. A slit which
rejoins at its bottom is deliberately not a free end.
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def overlap_profile(mask, role):
    """Coverage along an attached edge, in source pixels at each scan line.

    The two surfaces have matching velocities at their mount. Reserve extra
    material where the planned independent motion has leverage. The envelope
    is for the local swing alone, never for motion shared by both surfaces.
    """
    _, y, width, height = cv2.boundingRect(np.uint8(mask))
    reach = np.clip((np.arange(len(mask)) - y) / max(height - 1, 1), 0, 1)
    stroke = min(height * {"lock": 0.046, "pleat": 0.063, "train": 0.056}[role], 0.26 * width)
    # A two-pixel antialiasing allowance also covers rounding at a cut.
    return np.ceil(2.0 + stroke * reach**1.65).astype(np.int32)[:, None]


def read_alpha(layer, folder: Path):
    """Use a common physical pixel scale for antialiased guides of differing DPI."""
    with Image.open(folder / layer["image"]["path"]) as im:
        r = layer["rect"]
        scale = min(1.0, 680 / max(r["width"], r["height"]))
        size = tuple(max(1, round(r[key] * scale)) for key in ("width", "height"))
        return np.array(im.convert("RGBA").getchannel("A").resize(size, Image.Resampling.BOX))


def _ends(mask, cut):
    h, w = mask.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask[cut:])
    ends = []
    minimum = max(12, 0.0016 * mask.sum())
    for i, (_, y, _, length, area) in enumerate(stats[1:], 1):
        if y or length < max(6, 0.070 * h) or area < minimum:
            continue
        row, col = np.nonzero(labels[:length] == i)
        base = row < max(2, 0.08 * length)
        tip = row >= length - max(2, min(0.25 * length, 0.07 * h))
        ends.append(
            {
                "root": [float(np.mean(col[base]) / w), cut / h],
                "tip": [float(np.mean(col[tip]) / w), (cut + int(length)) / h],
                "weight": float(area / (w * h)),
            }
        )
    return sorted(ends, key=lambda p: p["root"][0])


def terminal_fan(alpha):
    """Find persistent free branches and their load points across alpha thresholds."""
    h, w = alpha.shape
    if min(h, w) < 14 or not np.any(alpha >= 64):
        return None
    best = None
    quality = 0
    masks = [np.uint8(alpha >= t) for t in (64, 128, 192)]
    for cut in np.unique(np.rint(np.linspace(0.32, 0.89, 24) * h).astype(int)):
        ends = _ends(masks[1], int(cut))
        if len(ends) < 2:
            continue
        lo, hi = (_ends(mask, int(cut)) for mask in (masks[0], masks[2]))
        # Validate that endpoints remain distinct at other opacities. No
        # duplicate votes for two thin strips joined by translucent pixels.
        agree = []
        for other in (lo, hi):
            used = set()
            match = set()
            for i, p in sorted(enumerate(ends), key=lambda z: -z[1]["weight"]):
                distances = [
                    (np.linalg.norm(np.subtract(p["tip"], e["tip"])), j)
                    for j, e in enumerate(other)
                    if j not in used
                ]
                if distances:
                    gap, index = min(distances)
                    if gap < 0.074:
                        used.add(index)
                        match.add(i)
            agree.append(match)
        stable = [
            dict(p, votes=1 + int(i in agree[0]) + int(i in agree[1]))
            for i, p in enumerate(ends)
            if i in agree[0] or i in agree[1]
        ]
        if len(stable) < 2:
            continue
        # Prefer a long fork over a cluster of tiny, late spikes.
        stable = sorted(sorted(stable, key=lambda p: -p["weight"])[:5], key=lambda p: p["root"][0])
        spread = np.ptp([p["tip"][0] for p in stable])
        if spread < 0.075:
            continue
        loads = sorted(
            (p["tip"][1] - p["root"][1]) * p["weight"] ** 0.25 * p["votes"] for p in stable
        )
        score = sum(loads[:-1]) * min(1, spread / 0.22)
        if score > quality:
            quality = score
            best = {
                "junction": int(cut) / h,
                "ends": stable,
                "confidence": "stable" if min(p["votes"] for p in stable) == 3 else "partial",
            }
    return best


def surface_plan(layer, alpha, role):
    """A compact guide shared by cutting, meshing and local deformation."""
    h, w = alpha.shape
    mask = alpha >= 96
    y, x = np.nonzero(mask)
    if not len(x):
        return {}
    free = mask[round(h * 0.55) :]
    left = np.argmax(free, axis=1)
    right = w - np.argmax(free[:, ::-1], axis=1)
    width = np.median((right - left)[free.any(axis=1)]) if free.any() else w
    r = layer["rect"]
    lever = float(r["height"])
    factor = lever / h
    looseness = min(1.0, max(0.0, 1 - (width / w) * r["width"] / lever))
    root = float(np.median(x[y <= y.min() + 0.12 * h]) / w)
    tip = float(np.median(x[y >= y.max() - 0.12 * h]) / w)
    return {
        "role": role,
        "root_x": round(root, 5),
        "tip_x": round(tip, 5),
        "slenderness": round(looseness, 4),
        "ink_fill": round(float(np.mean(mask)), 5),
        "underlap_px": round(
            float(overlap_profile(mask, role if role in ("pleat", "train") else "lock").max())
            * factor,
            2,
        ),
        "fan": terminal_fan(alpha),
    }
