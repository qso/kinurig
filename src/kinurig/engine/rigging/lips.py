"""Detect painted lip volume against the character's own face underpainting."""

import cv2
import numpy as np
from PIL import Image


def mouth_transition(layers, asset_dir):
    mouth = [row for row in layers if "mouth" in row.get("tags", ()) and not row.get("variant")]
    split = {word for row in mouth for word in row["tags"]} & {"upperlip", "lowerlip"}
    mode = "layered_lips" if split else "native"
    closed = [row for row in mouth if "closed" in row["tags"]]
    faces = [row for row in layers if "face" in row.get("tags", ()) and not row.get("variant")]
    if len(closed) != 1 or not any("open" in row["tags"] for row in mouth) or not faces:
        return {"mode": mode}

    lip = closed[0]
    face = max(faces, key=lambda row: row["rect"]["width"] * row["rect"]["height"])
    with Image.open(asset_dir / lip["image"]["path"]) as raw:
        sprite = raw.convert("RGBA")
    box = sprite.getchannel("A").point(lambda a: 255 if a >= 128 else 0).getbbox()
    if not box or box[2] - box[0] < 4:
        return {"mode": mode}
    lip_rect, face_rect = lip["rect"], face["rect"]
    pixel_w, pixel_h = lip_rect["width"] / sprite.width, lip_rect["height"] / sprite.height
    paint = np.asarray(sprite.crop(box))
    with Image.open(asset_dir / face["image"]["path"]) as raw:
        # Both cropped sprites can have different pixel densities. Read the
        # actual clean skin under the lip in the common neutral canvas frame.
        fx, fy = raw.width / face_rect["width"], raw.height / face_rect["height"]
        left = lip_rect["left"] - face_rect["left"]
        top = lip_rect["top"] - face_rect["top"]
        on_face = (
            (left + box[0] * pixel_w) * fx,
            (top + box[1] * pixel_h) * fy,
            (left + box[2] * pixel_w) * fx,
            (top + box[3] * pixel_h) * fy,
        )
        crop = raw.convert("RGBA").transform(
            (paint.shape[1], paint.shape[0]),
            Image.Transform.EXTENT,
            on_face,
            Image.Resampling.BILINEAR,
        )
    skin = np.asarray(crop)
    lip_lab = cv2.cvtColor(paint[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    skin_lab = cv2.cvtColor(skin[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    ink = (
        (paint[..., 3] >= 128)
        & (skin[..., 3] >= 128)
        & (np.linalg.norm(lip_lab - skin_lab, axis=2) > 25)
    )
    fraction = float(ink.sum() * pixel_h / (pixel_w * paint.shape[1] ** 2))
    result = {"mode": mode, "closed_paint_fraction": round(fraction, 4)}
    if fraction >= 0.14:
        # Keep the clean painted lip at exact closure, then hand off quickly so
        # neutral closed lips never ghost over the opening mouth aperture.
        if split == {"upperlip", "lowerlip"}:
            result["closed_visibility"] = [[0, 1], [0.03, 0.35], [0.06, 0], [1, 0]]
        elif not split:
            result.update(
                mode="painted_crossfade",
                closed_visibility=[
                    [0, 1],
                    [0.04, 0.50],
                    [0.10, 0],
                    [1, 0],
                ],
            )
    return result
