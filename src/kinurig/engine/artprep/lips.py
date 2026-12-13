"""Keep the two painted lip surfaces independent from the mouth cavity and closure line."""

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter


def split_painted_lips(lip, original, bare):
    """Detect a substantial painted vermilion. Line-art and dot mouths keep their original rig."""
    box = Image.fromarray(lip).getbbox()
    if not box:
        return None
    l, t, r, b = box
    region = np.s_[t:b, l:r]
    rgba = lip[region]
    ref = original[region][..., :3]
    skin = bare[region][..., :3]
    lab = cv2.cvtColor(ref, cv2.COLOR_RGB2LAB).astype(np.float32)
    base = cv2.cvtColor(skin, cv2.COLOR_RGB2LAB).astype(np.float32)
    difference = np.linalg.norm(lab - base, axis=2)
    core = (rgba[..., 3] > 106) & (difference > 29)
    n, labelling, stats, _ = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    )
    if n < 2:
        return None
    i = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    _, _, w, h, area = stats[i]
    # A pair of tapering corner strokes can look thick individually. A painted lip
    # connects across most of the mouth, carrying colour between the two corners.
    ink_width = np.ptp(np.flatnonzero(core.any(axis=0))) + 1
    if w < max(9, ink_width * 0.60) or h < max(4, w * 0.145) or area < w * w * 0.085:
        return None
    pigment = labelling == i
    # The macro base and reference can disagree about a little cast shadow below the
    # lower lip. Define the lips using true colour change, then include their own AA.
    color = np.linalg.norm(lab[..., 1:] - base[..., 1:], axis=2)
    if np.count_nonzero(pigment & (color > 10)) < max(8, 0.13 * area):
        return None
    # Keep strictly inside the true lip pigment without dilating bright face skin
    # into the split strips, and require enough height so upper/lower lips never
    # degrade into thin jagged slivers.
    y = np.arange(core.shape[0])[:, None]
    columns = np.flatnonzero(pigment.any(0))
    top = pigment[:, columns].argmax(0)
    bot = pigment.shape[0] - 1 - pigment[::-1, columns].argmax(0)
    luminance = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).astype(float)
    centre = top + 0.41 * (bot - top)
    near = np.abs(y - centre[None]) / np.maximum(2, (bot - top)[None])
    score = luminance[:, columns] + 29 * near
    score[~pigment[:, columns] | (near > 0.45)] = 1e4
    seam = np.interp(
        np.arange(core.shape[1]), columns, median_filter(score.argmin(0).astype(float), size=3)
    )
    upper = pigment & (y < seam[None, :])
    lower = pigment & (y > seam[None, :])
    upper_rows = np.flatnonzero(upper.any(axis=1))
    lower_rows = np.flatnonzero(lower.any(axis=1))
    if (
        min(upper[core].sum(), lower[core].sum()) < max(6, area * 0.13)
        or len(upper_rows) < 8
        or len(lower_rows) < 8
    ):
        return None
    result = []
    for owned in (upper, lower):
        dst = np.zeros_like(lip)
        dst[region][owned] = rgba[owned]
        result.append(dst)
    return result


def trim_inner_mouth(parts, variant):
    """Give the fitted cavity, teeth and tongue the inside of the open oral aperture only."""
    cover = np.maximum.reduce([p[..., 3] for p in parts.values()])
    box = Image.fromarray(cover).getbbox()
    if not box:
        return None
    l, t, r, b = box
    local = np.s_[t:b, l:r]
    alpha = cover[local] > 55
    n, lab, stats, _ = cv2.connectedComponentsWithStats(alpha.astype(np.uint8))
    if n < 2:
        return None
    mask = lab == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    cols = np.flatnonzero(mask.any(0))
    h, w = mask.shape
    if min(w, h) < 10 or len(cols) < 9:
        return None
    first = np.interp(np.arange(w), cols, mask[:, cols].argmax(0))
    last = np.interp(np.arange(w), cols, h - 1 - mask[::-1, cols].argmax(0))
    yy = np.arange(h)[:, None]
    ch = np.maximum(2, last - first)
    v = (yy - first[None]) / ch[None]
    pixel = variant[local][..., :3]
    value = cv2.cvtColor(pixel, cv2.COLOR_RGB2GRAY).astype(np.float32)
    neighborhood = cv2.GaussianBlur(value, (1, 0), max(1.0, h * 0.048))
    valley = value - neighborhood

    def trace(prior, lo, hi):
        cost = valley * 1.2 + value * 0.16 + 36 * ((v - prior) / max(0.03, hi - lo)) ** 2
        allowed = (v >= lo) & (v <= hi) & mask
        cost[~allowed] = 1000 + 100 * np.abs(v[~allowed] - prior)
        step = max(2, round(h / w * 3))
        shifts = np.arange(-step, step + 1)
        paths = np.zeros((w, h), np.int32)
        prev = cost[:, cols[0]]
        for col in range(cols[0] + 1, cols[-1] + 1):
            padded = np.pad(prev, step, constant_values=1e6)
            choices = np.stack(
                [padded[step + k : step + k + h] + abs(k) * 2.0 + k * k * 0.38 for k in shifts]
            )
            win = choices.argmin(0)
            paths[col] = shifts[win]
            prev = cost[:, col] + choices[win, np.arange(h)]
        out = np.zeros(w, float)
        row = int(prev.argmin())
        for x in range(cols[-1], cols[0] - 1, -1):
            out[x] = row
            row = int(np.clip(row + paths[x, row], 0, h - 1))
        return median_filter(out, size=3)

    upper = trace(0.12, -0.03, 0.32)
    lower = trace(0.74, 0.53, 0.94)
    # Restrict to occupied columns; outside the corners the rays must meet smoothly.
    if np.median((lower - upper)[cols]) < max(4, h * 0.27):
        return None
    weight = (
        np.clip(np.minimum(yy - upper[None, :] + 0.15, lower[None, :] - yy + 0.20), 0, 1) * mask
    )
    before = {key: part[local].copy() for key, part in parts.items()}
    for key, part in parts.items():
        tile = part[local]
        keep = weight
        if key == "upper_teeth":
            labcol = cv2.cvtColor(pixel, cv2.COLOR_RGB2LAB).astype(float)
            light = (
                (labcol[..., 0] > 161)
                & (np.linalg.norm(labcol[..., 1:] - 128, axis=2) < 31)
                & (tile[..., 3] > 12)
            )
            if light.any():
                light = cv2.dilate(light.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                keep = keep * light
        # Every generated surface uses its own correct original material inside the
        # independently traced oral outline. Sibling assets keep their clean backing.
        tile[..., 3] = np.rint(tile[..., 3] * keep).astype(np.uint8)
        tile[tile[..., 3] == 0] = 0
    if any(not part[local][..., 3].any() for part in parts.values()):
        for key, part in parts.items():
            part[local] = before[key]
        return None
    return {
        "removed_pixels": {
            k: int(((before[k][..., 3] > 25) & (p[local][..., 3] <= 25)).sum())
            for k, p in parts.items()
        },
    }
