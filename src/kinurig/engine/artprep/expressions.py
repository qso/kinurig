"""Registered AI-drawn expression overlays in native face-crop coordinates."""

import cv2
import numpy as np
from PIL import Image

from .eyes_mouth import align_and_detint_variant

EXPRESSION_ART = {
    "blush": (
        "ParamExprBlush",
        (
            "a plainly visible warm rose blush on BOTH upper cheeks, feathered at its edges, "
            "with a few delicate painterly diagonal blush strokes; keep all existing facial marks"
        ),
    ),
    "star_eyes": (
        "ParamExprStarEyes",
        (
            "one unmistakable, brilliant five-point golden star INSIDE each existing iris, centered "
            "over the pupil. The stars fill roughly two thirds of each iris and have clean points"
        ),
    ),
    "heart_eyes": (
        "ParamExprHeartEyes",
        (
            "one unmistakable glowing cherry-pink heart INSIDE each existing iris, centered over "
            "the pupil and filling two thirds of its diameter, both eyes looking straight ahead"
        ),
    ),
    "tears": (
        "ParamExprTears",
        (
            "two visibly distinct translucent jewel-like tear droplets catching pale aqua light "
            "just below the outer lower eyelids. Keep both eyes open and unchanged"
        ),
    ),
}


def expression_prompt(name):
    return (
        "Make an exactly registered texture variant of the supplied head crop. Add "
        + EXPRESSION_ART[name][1]
        + ". Keep the exact eye outlines, iris size, lids, pupils' positions, nose, mouth, cheeks, "
        "hairstyle, expression, pose, crop, scale, transparency and original brushwork everywhere "
        "else. Do not draw decorative effects outside the face. Return the complete edited head, "
        "at its original position on the same transparent canvas."
    )


def _cheek_mask(aperture, head_skin, hair_alpha, tears):
    ys, xs = np.nonzero(aperture[..., 3] >= 96)
    width, height = np.ptp(xs) + 1, np.ptp(ys) + 1
    x, y = (xs.min() + xs.max()) / 2, ys.max()
    yy, xx = np.ogrid[: aperture.shape[0], : aperture.shape[1]]
    dx = (xx - x) / (width * (0.63 if tears else 0.90))
    dy = (yy - y - (0.45 if tears else 0.82) * height) / (height * (1.15 if tears else 1.30))
    return (
        (dx * dx + dy * dy < 1)
        & (yy >= ys.min() + 0.64 * height)
        & (head_skin[..., 3] > 180)
        & (hair_alpha < 96)
        & (aperture[..., 3] < 32)
    )


def _colored_overlay(source, painted, mask, name):
    original = source[..., :3].astype(np.float32)
    delta = painted[..., :3].astype(np.float32) - original
    # Recover a translucent foreground capable of reconstructing the edited colour. This
    # keeps the original cheek's texture on the skin when it turns under a blush.
    needed = np.where(
        delta > 0, delta / np.maximum(1, 255 - original), -delta / np.maximum(1, original)
    )
    alpha = needed.max(axis=2)
    strength = np.abs(delta).max(axis=2)
    if name == "blush":
        base_lab = cv2.cvtColor(source[..., :3], cv2.COLOR_RGB2LAB).astype(np.int16)
        new_lab = cv2.cvtColor(painted[..., :3], cv2.COLOR_RGB2LAB).astype(np.int16)
        # Redness relative to the unedited skin works on dark as well as pale complexions.
        evidence = new_lab[..., 1] - base_lab[..., 1]
        gate = np.clip((evidence - 1.5) / 4, 0, 1)
    else:
        gate = np.clip((strength - 10) / 12, 0, 1)
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    feather = np.clip(distance / max(1, source.shape[0] / 600), 0, 1)
    # A bit of the existing colour in the inferred ink avoids saturated roundoff when
    # a near-white highlight or a dark iris constrains one channel's alpha.
    alpha = np.minimum(1.0, alpha * 1.20)
    color = original + delta / np.maximum(alpha[..., None], 1 / 255)
    layer = np.zeros_like(source)
    layer[..., 3] = np.rint(255 * alpha * gate * feather)
    layer[..., :3] = np.rint(np.clip(color, 0, 255))
    layer[layer[..., 3] < 3] = 0
    return layer, strength


def add_expression_art(add, entries, reference, face_skin, hair_alpha, eyes, variants):
    """Keep only painted colour changes within each cheek or visible pupil, on its own mesh."""
    report = {}
    for name, path in variants.items():
        is_pupil = name in ("star_eyes", "heart_eyes")
        if is_pupil:
            masks = [
                (eye["iris"][..., 3] > 128)
                & (eye["white"][..., 3] > 96)
                & (eye["eyelash"][..., 3] < 64)
                & (hair_alpha < 96)
                for eye in eyes
            ]
        else:
            masks = [
                _cheek_mask(eye["white"], face_skin, hair_alpha, name == "tears") for eye in eyes
            ]
        edit = np.logical_or.reduce(masks).astype(np.uint8)
        with Image.open(path) as image:
            edited = np.asarray(
                image.convert("RGBA").resize(reference.shape[:2][::-1], Image.Resampling.LANCZOS)
            )
        # Estimate the registration on unchanged landmarks outside a generous edit area.
        dilate = max(3, int(reference.shape[0] * 0.015) | 1)
        align_mask = cv2.dilate(
            edit, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate))
        )
        aligned = align_and_detint_variant(
            reference, edited, align_mask, max_shift_px=max(3.0, reference.shape[0] * 0.007)
        )
        evidence = {}
        for suffix, side, mask in zip(("l", "r"), ("left", "right"), masks, strict=True):
            layer, change = _colored_overlay(reference, aligned, mask, name)
            significant = (layer[..., 3] >= 22) & (change > (8 if name == "blush" else 16))
            count = int(significant.sum())
            if count < max(7, mask.sum() * (0.012 if name in ("tears", "blush") else 0.035)):
                raise ValueError(f"{name} 的{side}侧差分缺少可辨认的绘制变化，请复核表情图")
            tags = (
                "eye iris pupil"
                if is_pupil
                else ("face detail blush" if name == "blush" else "face detail")
            )
            group = f"Head/Eye_{suffix}" if is_pupil else "Head/Expressions"
            add(f"expr_{name}_{suffix}", layer, tags + " " + side, group, True)
            entry = entries.pop()
            entry["variant"] = {"type": "toggle", "parameter": EXPRESSION_ART[name][0]}
            owner = "iris_" + suffix if is_pupil else "face"
            parent = next(i for i, layer in enumerate(entries) if layer.get("id") == owner)
            entries.insert(parent + 1, entry)
            evidence[suffix] = {"painted_pixels": count, "region_pixels": int(mask.sum())}
        report[name] = {"parameter": EXPRESSION_ART[name][0], "sides": evidence}
    return report
