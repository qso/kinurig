"""Recover the approved paint on exposed, single-owner translucent fabric and hair."""

import os
import tempfile

import cv2
import numpy as np
from PIL import Image

from ..models.schemas import LayoutManifest
from ..packaging.psd_builder import visible_in_neutral_pose


def restore_sheer_paint(manifest_path):
    # Count real neutral brush marks, including a faint overlapping underdrawing.
    # This pass never adds a mark to the model or recolors paint hidden by another part.
    layout = LayoutManifest.model_validate_json(manifest_path.read_bytes())
    root = manifest_path.parent
    width, height = layout.canvas.width, layout.canvas.height
    contributors = np.zeros((height, width), np.uint16)
    groups = {g.path: g for g in layout.groups}
    candidates = []
    original = None
    for layer in layout.layers:
        if not layer.reference and not visible_in_neutral_pose(layer):
            continue
        opacity = layer.opacity
        path = (layer.group or "").split("/")
        for i in range(1, len(path) + 1):
            group = groups.get("/".join(path[:i]))
            if group:
                opacity *= group.opacity if group.visible else 0
        if not opacity:
            continue
        rect = layer.rect
        x, y, w, h = (round(v) for v in (rect.left, rect.top, rect.width, rect.height))
        if w <= 0 or h <= 0:
            continue
        asset = root / layer.image.path
        with Image.open(asset) as source:
            frame = source.convert("RGBA")
            native = frame.size == (w, h)
            if not native:
                frame = frame.resize((w, h), Image.Resampling.LANCZOS)
        if layer.reference:
            if original is None:
                canvas = Image.new("RGBA", (width, height))
                canvas.alpha_composite(frame, (x, y))
                original = np.asarray(canvas)
            continue
        l, t, r, b = max(x, 0), max(y, 0), min(x + w, width), min(y + h, height)
        if r <= l or b <= t:
            continue
        extent = np.s_[t:b, l:r]
        local = np.s_[t - y : b - y, l - x : r - x]
        alpha = np.asarray(frame.getchannel("A"))[local]
        contributors[extent] += alpha * opacity > 2
        tags = set(layer.tags)
        if (
            native
            and opacity == 1
            and not layer.variant
            and tags & {"hair", "ribbon", "skirt", "bottom", "sleeve", "accessory", "tail", "top"}
        ):
            candidates.append((layer, asset, extent, local))
    if original is None:
        return {}
    # A one-pixel registration mismatch at another part's edge should retain its generated underpaint.
    isolated = (cv2.dilate((contributors > 1).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0) & (
        contributors == 1
    )
    report = {}
    for layer, asset, extent, local in candidates:
        with Image.open(asset) as source:
            paint = np.array(source.convert("RGBA"))
        block = paint[local]
        alpha = block[..., 3]
        ref = original[extent]
        source_alpha = ref[..., 3]
        common = (alpha > 2) & (source_alpha > 2)
        translucent = (alpha < 250) | (source_alpha < 250)
        # Compare unassociated colors. A new dark hair plate must not inherit an adjacent light face.
        color_diff = np.max(np.abs(block[..., :3].astype(np.int16) - ref[..., :3]), axis=2)
        mask = isolated[extent] & common & translucent & (color_diff <= 55)
        if "skirt" in layer.tags:
            # Repeated decomposition can paint the same sheer dye progressively
            # darker. Trust isolated fabric with matching chroma direction even
            # when the neutral background has lightened the approved swatch.
            def chroma(rgba):
                rgb = rgba[..., :3].astype(np.float32)
                return rgb - rgb.mean(axis=2, keepdims=True)

            a, b = chroma(block), chroma(ref)
            product = np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2)
            same_dye = (product > 75) & ((a * b).sum(axis=2) > 0.72 * product)
            mask |= (
                isolated[extent]
                & (alpha > 130)
                & (source_alpha > 130)
                & (color_diff < 135)
                & same_dye
            )
        mask &= np.any(block != ref, axis=2)
        if not np.any(mask):
            continue
        block[mask] = ref[mask]
        with tempfile.NamedTemporaryFile(dir=asset.parent, suffix=".png", delete=False) as tmp:
            temp = tmp.name
        try:
            Image.fromarray(paint).save(temp)
            os.replace(temp, asset)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)
        report[layer.id] = int(np.count_nonzero(mask))
    return report
