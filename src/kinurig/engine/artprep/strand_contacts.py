"""Keep an adjacent earlobe or jewel out of the moving edge of a front lock."""

from __future__ import annotations

from collections import Counter

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from .turn_paint import _ease


def _on_grid(source, target, folder):
    """Resample the supporting layer at the lock's own pixel density."""
    image = target["image"]
    shape = (image["width"], image["height"])
    a, b = source["rect"], target["rect"]
    sx, sy = (source["image"][k] / a[k] for k in ("width", "height"))
    scale = (sx * b["width"] / shape[0], sy * b["height"] / shape[1])
    offset = (sx * (b["left"] - a["left"]), sy * (b["top"] - a["top"]))
    transform = (scale[0], 0, offset[0], 0, scale[1], offset[1])
    with Image.open(folder / source["image"]["path"]) as im:
        return np.array(
            im.convert("RGBA").transform(
                shape, Image.Transform.AFFINE, transform, Image.Resampling.BILINEAR
            )
        )


def _remove_tint(rgba, support, reach):
    """Recover the strand's chroma only where the contaminant is independently supported."""
    alpha = rgba[..., 3]
    on_strand = alpha > 24
    behind = support[..., 3] > 164
    if (behind & on_strand).sum() < 4 or min(on_strand.shape) < 6:
        return None
    local = cv2.distanceTransform(np.uint8(~behind), cv2.DIST_L2, 5) <= reach
    shared = on_strand & local
    edge = cv2.distanceTransform(np.uint8(on_strand), cv2.DIST_L2, 5) <= reach * 1.4
    clean = ~local & (alpha > 220)
    if clean.sum() < max(28, on_strand.sum() * 0.22):
        return None

    # Opponent colours remove most luminance variation between the outline,
    # shadow and highlight. A similar-colour ear provides no usable evidence.
    def chroma(pixels):
        return pixels[..., [0, 2]].astype(float) - pixels[..., 1:2]

    color = chroma(rgba)
    strand = np.median(color[clean], axis=0)
    other = np.median(chroma(support)[behind & local], axis=0)
    axis = other - strand
    length = np.linalg.norm(axis)
    if length < 22:
        return None
    offset = (color - strand) @ (axis / length)
    limit = max(12, float(np.percentile(offset[clean], 97)) + 4)
    if limit > length * 0.7:
        return None
    weight = _ease((offset - limit) / max(9, length * 0.41))
    suspect = (weight > 0.1) & shared
    mask = suspect & edge
    if mask.sum() < 4 or mask.sum() > on_strand.sum() * 0.18:
        return None
    # A real two-tone interior, a dyed tip and a motif enclosed by strand
    # pixels do not bleed in from the outside of the matte.
    count, labels = cv2.connectedComponents(np.uint8(suspect))
    rim = on_strand & cv2.dilate(np.uint8(~on_strand), np.ones((3, 3), np.uint8)).astype(bool)
    reaches_rim = np.bincount(labels[rim], minlength=count) > 0
    inside = np.bincount(labels[suspect & ~edge], minlength=count)
    total = np.bincount(labels[suspect], minlength=count)
    mask &= (reaches_rim & (inside <= total * 0.2))[labels]
    if mask.sum() < 4:
        return None
    good = (alpha > 170) & (offset < limit * 0.7)
    if not good.any():
        return None
    distance, nearest = distance_transform_edt(~good, return_indices=True)
    mask &= distance < reach * 1.8
    if mask.sum() < 4:
        return None
    rgb = rgba[mask, :3].astype(float)
    sample = rgba[tuple(nearest[:, mask])][:, :3].astype(float)
    luminance = (rgb - sample) @ [0.299, 0.587, 0.114]
    restored = sample + np.clip(luminance, -55, 35)[:, None]
    blend = weight[mask, None]
    out = np.clip(np.rint(rgb + blend * (restored - rgb)), 0, 255).astype(np.uint8)
    return mask, out


def separate_strands(layers, folder, *, registered=None):
    """Only process independent front locks in a machine-created stack, front to back."""

    def usable(row):
        return not row.get("variant") and row.get("visible", True) and row.get("opacity", 1) > 0

    faces = [r for r in layers if usable(r) and r.get("tags") == ["face"]]
    if len(faces) != 1:
        return {}
    width = faces[0]["rect"]["width"]
    paths = Counter(row["image"]["path"] for row in layers)
    report = {}
    for i, row in enumerate(layers):
        key = row.get("id")
        if not key or (registered is not None and key not in registered):
            continue
        if not usable(row) or not {"hair", "front"} <= set(row.get("tags", [])):
            continue
        rect = row["rect"]
        file = row["image"]["path"]
        if paths[file] != 1 or rect["width"] >= 0.6 * width or rect["height"] < rect["width"]:
            continue
        others = [r for r in layers[i + 1 :] if usable(r) and "ear" in r.get("tags", [])]
        if not others:
            continue
        with Image.open(folder / file) as im:
            rgba = np.array(im.convert("RGBA"))
        reach = max(1.6, 0.017 * width) * rgba.shape[1] / rect["width"]
        source = rgba.copy()
        hits = {}
        # Test against the original layer each time so one repair cannot
        # contaminate another's clean colour sample. Frontmost support wins.
        for other in reversed(others):
            support = _on_grid(other, row, folder)
            result = _remove_tint(source, support, reach)
            if result is None:
                continue
            mask, rgb = result
            rgba[mask, :3] = rgb
            hits[other.get("id") or other["name"]] = int(mask.sum())
        changed = int((rgba != source).any(axis=2).sum())
        if changed:
            Image.fromarray(rgba).save(folder / file)
            report[key] = {"support": hits, "pixels": changed}
    return report
