"""Calibrate a translucent cloth's coverage against separately painted hair behind it."""

import cv2
import numpy as np
from PIL import Image

from ..models.schemas import LayoutManifest
from ..packaging.psd_builder import visible_in_neutral_pose


def register_exposed_hair(manifest):
    """Calibrate the combined alpha of several true tresses where ONLY hair is visible."""
    from .garment_registration import register_clothing

    layout = LayoutManifest.model_validate_json(manifest.read_bytes())
    root = manifest.parent
    size = (layout.canvas.width, layout.canvas.height)
    composite = Image.new("RGBA", size)
    other = np.zeros(size[::-1], np.uint8)
    rows, sources = [], []
    reference = None
    for row in layout.layers:
        if not row.reference and not visible_in_neutral_pose(row):
            continue
        x, y, w, h = (
            round(v) for v in (row.rect.left, row.rect.top, row.rect.width, row.rect.height)
        )
        if min(x, y) < 0 or x + w > size[0] or y + h > size[1]:
            continue
        crop = np.s_[y : y + h, x : x + w]
        with Image.open(root / row.image.path) as im:
            native = im.size == (w, h)
            im = im.convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)
        if row.reference:
            if native and im.size == size:
                reference = np.asarray(im)
        elif native and "hair" in row.tags and row.opacity == 1:
            canvas = np.zeros((*size[::-1], 4), np.uint8)
            canvas[crop] = np.asarray(im)
            composite.alpha_composite(im, (x, y))
            rows.append((row.id, canvas, row.tags, row.group or ""))
            sources.append((row.image.path, crop, np.asarray(im)))
        else:
            np.maximum(other[crop], np.asarray(im.getchannel("A")), out=other[crop])
    if reference is None or len(rows) < 2:
        return {}
    blocked = cv2.dilate((other > 3).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    baseline = np.asarray(composite)
    a, b = (im[..., :3].astype(np.float32) for im in (baseline, reference))
    raw_delta = np.abs(a - b).max(axis=2)
    cast = (a - a.mean(axis=2, keepdims=True)) - (b - b.mean(axis=2, keepdims=True))
    # Neighbouring skin, metal, or cloth cannot determine a strand's pigmentation.
    # Retain its artist-painted undercolour where the reference disagrees in dye hue.
    same_dye = (raw_delta <= 55) | ((np.abs(cast).max(axis=2) < 14) & (raw_delta < 90))
    use = ~blocked & (baseline[..., 3] > 1) & same_dye & (reference[..., 3] > 2)
    cut = ~blocked & (reference[..., 3] == 0) & (baseline[..., 3] > 0)
    target = np.where(use[..., None], reference, baseline)
    register_clothing(rows, target, target)
    result = {}
    for (_, paint, _, _), (path, crop, previous) in zip(rows, sources, strict=True):
        tile = previous.copy()
        tile[use[crop]] = paint[crop][use[crop]]
        tile[cut[crop]] = 0
        diff = np.any(tile != previous, axis=2)
        if diff.any():
            Image.fromarray(tile).save(root / path)
            result[path] = int(diff.sum())
    return result


def register_fabric_over_hair(manifest):
    layout = LayoutManifest.model_validate_json(manifest.read_bytes())
    base = manifest.parent
    w, h = layout.canvas.width, layout.canvas.height
    layers = []
    uppermost = np.zeros((h, w), np.uint16)
    reference = None
    for row in layout.layers:
        if row.reference:
            with Image.open(base / row.image.path) as image:
                if image.size == (w, h):
                    reference = np.array(image.convert("RGBA"))
            continue
        if not visible_in_neutral_pose(row):
            continue
        rect = row.rect
        x, y, pw, ph = (round(e) for e in (rect.left, rect.top, rect.width, rect.height))
        if min(x, y) < 0 or x + pw > w or y + ph > h:
            continue
        with Image.open(base / row.image.path) as im:
            native = im.size == (pw, ph)
            paint = np.asarray(im.convert("RGBA").resize((pw, ph), Image.Resampling.LANCZOS))
        box = np.s_[y : y + ph, x : x + pw]
        layers.append((row, (x, y), box, native, paint))
        uppermost[box][paint[..., 3] > 3] = len(layers)
    if reference is None:
        return {}
    backing = Image.new("RGBA", (w, h))
    hair = np.zeros((h, w), np.float32)
    result = {}
    for idx, (row, xy, roi, native, paint) in enumerate(layers, 1):
        a = paint[..., 3].astype(np.float32) / 255
        if native and "ribbon" in row.tags:
            x, y = xy
            ph, pw = a.shape
            lower = np.array(backing.crop((x, y, x + pw, y + ph)))
            ref = reference[roi]
            # A nearly opaque, independently painted lock is a known background.
            # Other costume layers, skin and fringe occlusions cannot constrain
            # the silk's optical density in the same way.
            observe = (uppermost[roi] == idx) & (hair[roi] > 0.83)
            observe &= (a > 0.04) & (a < 0.97) & (ref[..., 3] > 244) & (lower[..., 3] > 248)
            if observe.sum() > 48:
                floor = lower[..., :3].astype(np.float32)
                direction = paint[..., :3].astype(np.float32) - floor
                dist = np.sum(direction * direction, axis=2)
                observe &= dist > 45**2
                target = ref[..., :3].astype(np.float32) - floor
                fit = (target * direction).sum(axis=2) / np.maximum(1, dist)
                err = np.abs(target - fit[..., None] * direction).max(axis=2)
                observe &= (err < 21) & (fit >= -0.015) & (fit <= 1.015)
                count = cv2.GaussianBlur(observe.astype(np.float32), (0, 0), 3)
                correction = cv2.GaussianBlur(np.clip(fit - a, -0.40, 0.40) * observe, (0, 0), 3)
                corrected = np.clip(a + correction / np.maximum(0.08, count), 0.025, 0.985)
                before = np.abs(target - a[..., None] * direction).max(axis=2)
                after = np.abs(target - corrected[..., None] * direction).max(axis=2)
                use = observe & (count > 0.40) & (after + 3 < before)
                if use.any():
                    paint = paint.copy()
                    a[use] = corrected[use]
                    paint[..., 3][use] = np.rint(a[use] * 255).astype(np.uint8)
                    Image.fromarray(paint).save(base / row.image.path)
                    result[row.id] = {
                        "pixels": int(use.sum()),
                        "mean_error_reduction": round(float((before - after)[use].mean()), 2),
                    }
        hair[roi] *= 1 - a
        if "hair" in row.tags:
            hair[roi] += a
        backing.alpha_composite(Image.fromarray(paint), xy)
    return result
