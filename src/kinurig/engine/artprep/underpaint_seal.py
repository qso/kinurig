"""Universal occluded-underpaint sealing, open-lip restoration, and facial cross-axis hygiene.

Prevents five recurring failure modes across all AI-decomposed characters:
1. Neck-to-jaw seam gap at large head yaw/tilt -> smoothly extend neck skin upward
   into the lower face interior (strictly behind face paint, never exceeding jaw width).
2. Thigh-to-pelvis seam gap at large torso turn -> smoothly extend upper thighs upward
   behind the skirt/pelvis garment. Check animated registration separately.
3. Back-hair separation/black holes behind head -> seal internal cavities strictly INSIDE
   the existing back-hair outer silhouette (never painting outside the drawn hair boundary).
4. Forehead cross-axis & fragment hygiene -> re-tag forehead-centered jewelry inside the
   face box as `face detail`, and drop sparse vertical-cut forehead wisp fragments.
5. Open-mouth lower-lip disappearance / ghosting -> extract clean, high-res painted open
   upper/lower lips directly from the NB3 open-mouth expression artwork when available,
   replacing jagged thin closed-lip slivers.
"""

from __future__ import annotations

import copy
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes

from .cleanup import clean_alpha_haze


def _extend_neck_image(
    neck_path: Path,
    neck_rect: dict,
    face_rect: dict,
    out_path: Path,
) -> tuple[dict, tuple[int, int]] | None:
    """Extend neck skin upward as a soft rounded dome tucked behind the face."""
    with Image.open(neck_path) as raw:
        neck = np.array(raw.convert("RGBA"))
    h, w = neck.shape[:2]
    if h < 8 or w < 8:
        return None
    scale_y = neck_rect["height"] / h
    scale_x = neck_rect["width"] / w
    face_bottom = face_rect["top"] + face_rect["height"]
    desired_top = face_bottom - face_rect["height"] * 0.34
    extra_canvas = max(0.0, neck_rect["top"] - desired_top)
    extra_px = round(extra_canvas / max(scale_y, 1e-4))
    if extra_px < 4:
        return None

    alpha = neck[..., 3] > 140
    top_rows = alpha[: max(4, int(h * 0.30))]
    _ys, xs = np.nonzero(top_rows)
    if xs.size < 16:
        return None
    col_l, col_r = int(np.percentile(xs, 12)), int(np.percentile(xs, 88))
    if col_r - col_l < 6:
        return None
    max_dome_w = max(8, round((face_rect["width"] * 0.56) / max(scale_x, 1e-4)))
    cx = (col_l + col_r) / 2.0
    half_w = min((col_r - col_l) * 0.46, max_dome_w * 0.5)
    dom_l = max(0, round(cx - half_w))
    dom_r = min(w - 1, round(cx + half_w))
    if dom_r - dom_l < 6:
        return None

    sample_rgb = np.zeros((w, 3), dtype=np.float32)
    sample_ok = np.zeros(w, dtype=bool)
    for x in range(dom_l, dom_r + 1):
        col_y = np.flatnonzero(neck[:, x, 3] > 180)
        if col_y.size < 4:
            continue
        y_start = int(col_y[0])
        y_band = col_y[
            (col_y >= y_start + 3) & (col_y <= min(h - 1, y_start + max(8, int(h * 0.18))))
        ]
        if y_band.size == 0:
            y_band = col_y[: min(6, col_y.size)]
        sample_rgb[x] = np.median(neck[y_band, x, :3], axis=0)
        sample_ok[x] = True

    valid_x = np.flatnonzero(sample_ok)
    if valid_x.size < 4:
        return None
    for ch in range(3):
        sample_rgb[dom_l : dom_r + 1, ch] = np.interp(
            np.arange(dom_l, dom_r + 1), valid_x, sample_rgb[valid_x, ch]
        )
    band = sample_rgb[dom_l : dom_r + 1].copy()
    k = max(3, round((dom_r - dom_l) * 0.15) | 1)
    band = cv2.GaussianBlur(band[None, :, :], (k, 1), 0)[0]
    sample_rgb[dom_l : dom_r + 1] = band

    out_h = h + extra_px
    extended = np.zeros((out_h, w, 4), dtype=np.uint8)
    dome_base_y = extra_px + min(h - 1, max(6, int(h * 0.22)))
    yy, xx = np.indices((out_h, w))
    rx = max(3.0, (dom_r - dom_l) * 0.5)
    ry = max(4.0, dome_base_y - 2.0)
    dx = (xx - cx) / rx
    dy = np.maximum(0.0, (dome_base_y - yy) / ry)
    taper = 1.0 - 0.18 * np.clip(dy, 0.0, 1.0)
    ellipse = (dx / np.maximum(0.2, taper)) ** 2 + dy**2
    inside = (yy <= dome_base_y) & (ellipse <= 1.0)
    dist = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5)
    dome_alpha = np.clip(dist / 3.0, 0.0, 1.0)

    dome_rgba = np.zeros((out_h, w, 4), dtype=np.uint8)
    for ch in range(3):
        dome_rgba[:, dom_l : dom_r + 1, ch] = np.clip(
            np.rint(sample_rgb[dom_l : dom_r + 1, ch])[None, :], 0, 255
        ).astype(np.uint8)
    dome_rgba[..., 3] = np.rint(dome_alpha * 255.0).astype(np.uint8)

    extended[extra_px:, :, :] = neck
    src_a = extended[..., 3:4].astype(np.float32) / 255.0
    dst_a = dome_rgba[..., 3:4].astype(np.float32) / 255.0
    out_a = src_a + dst_a * (1.0 - src_a)
    safe_a = np.where(out_a > 1e-5, out_a, 1.0)
    out_rgb = (
        extended[..., :3].astype(np.float32) * src_a
        + dome_rgba[..., :3].astype(np.float32) * dst_a * (1.0 - src_a)
    ) / safe_a
    merged = np.zeros_like(extended)
    merged[..., :3] = np.clip(np.rint(out_rgb), 0, 255).astype(np.uint8)
    merged[..., 3] = np.clip(np.rint(out_a[..., 0] * 255.0), 0, 255).astype(np.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(merged, "RGBA").save(out_path)
    new_rect = {
        "left": neck_rect["left"],
        "top": neck_rect["top"] - extra_px * scale_y,
        "width": neck_rect["width"],
        "height": neck_rect["height"] + extra_px * scale_y,
    }
    return new_rect, (w, out_h)


def _extend_thigh_image(
    leg_path: Path,
    leg_rect: dict,
    pelvis_top: float,
    pelvis_cover_mask: np.ndarray | None,
    canvas_size: tuple[int, int] | None,
    out_path: Path,
) -> tuple[dict, tuple[int, int], int] | None:
    """Extend upper thigh softly upward strictly INSIDE the pelvis/garment cover mask.

    Any added extension pixel outside `pelvis_cover_mask` is clipped to zero so a narrow
    waist is protected at rest. Rotation requires a separate check on the compiled meshes.
    """
    with Image.open(leg_path) as raw:
        leg = np.array(raw.convert("RGBA"))
    h, w = leg.shape[:2]
    if h < 24 or w < 10:
        return None
    scale_y = leg_rect["height"] / h
    scale_x = leg_rect["width"] / w
    desired_top = max(pelvis_top, leg_rect["top"] - leg_rect["height"] * 0.13)
    extra_canvas = max(0.0, leg_rect["top"] - desired_top)
    extra_px = round(extra_canvas / max(scale_y, 1e-4))
    if extra_px < 4:
        return None

    alpha = leg[..., 3] > 140
    top_band = alpha[: max(6, int(h * 0.16))]
    _ys, xs = np.nonzero(top_band)
    if xs.size < 16:
        return None
    col_l, col_r = int(np.percentile(xs, 6)), int(np.percentile(xs, 94))
    if col_r - col_l < 6:
        return None
    cx = (col_l + col_r) / 2.0
    half_w = (col_r - col_l) * 0.48
    dom_l = max(0, round(cx - half_w))
    dom_r = min(w - 1, round(cx + half_w))

    sample_rgb = np.zeros((w, 3), dtype=np.float32)
    sample_ok = np.zeros(w, dtype=bool)
    for x in range(dom_l, dom_r + 1):
        col_y = np.flatnonzero(leg[:, x, 3] > 180)
        if col_y.size < 4:
            continue
        y0 = int(col_y[0])
        y_band = col_y[(col_y >= y0 + 2) & (col_y <= min(h - 1, y0 + max(8, int(h * 0.10))))]
        if y_band.size == 0:
            y_band = col_y[: min(6, col_y.size)]
        sample_rgb[x] = np.median(leg[y_band, x, :3], axis=0)
        sample_ok[x] = True

    valid_x = np.flatnonzero(sample_ok)
    if valid_x.size < 4:
        return None
    for ch in range(3):
        sample_rgb[dom_l : dom_r + 1, ch] = np.interp(
            np.arange(dom_l, dom_r + 1), valid_x, sample_rgb[valid_x, ch]
        )
    band = sample_rgb[dom_l : dom_r + 1].copy()
    k = max(3, round((dom_r - dom_l) * 0.12) | 1)
    band = cv2.GaussianBlur(band[None, :, :], (k, 1), 0)[0]
    sample_rgb[dom_l : dom_r + 1] = band

    out_h = h + extra_px
    new_top = leg_rect["top"] - extra_px * scale_y
    extended = np.zeros((out_h, w, 4), dtype=np.uint8)
    dome_base_y = extra_px + min(h - 1, max(8, int(h * 0.12)))
    yy, xx = np.indices((out_h, w))
    rx = max(3.0, (dom_r - dom_l) * 0.5)
    ry = max(4.0, dome_base_y - 2.0)
    dx = (xx - cx) / rx
    dy = np.maximum(0.0, (dome_base_y - yy) / ry)
    ellipse = dx**2 + (dy * 0.92) ** 2
    inside = (yy <= dome_base_y) & (ellipse <= 1.0)

    # Strictly intersect newly added thigh extension with the safe interior of
    # overlapping pelvis/skirt/top garments at rest.
    leaked_px = 0
    if pelvis_cover_mask is not None and canvas_size is not None:
        cw, ch = canvas_size
        gx = np.clip(np.rint(leg_rect["left"] + xx * scale_x).astype(int), 0, cw - 1)
        gy = np.clip(np.rint(new_top + yy * scale_y).astype(int), 0, ch - 1)
        safe_cover = pelvis_cover_mask[gy, gx]
        inside &= safe_cover
        if not inside.any():
            return None

    dist = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5)
    dome_alpha = np.clip(dist / 3.0, 0.0, 1.0)

    dome_rgba = np.zeros((out_h, w, 4), dtype=np.uint8)
    for ch in range(3):
        dome_rgba[:, dom_l : dom_r + 1, ch] = np.clip(
            np.rint(sample_rgb[dom_l : dom_r + 1, ch])[None, :], 0, 255
        ).astype(np.uint8)
    dome_rgba[..., 3] = np.rint(dome_alpha * 255.0).astype(np.uint8)

    extended[extra_px:, :, :] = leg
    src_a = extended[..., 3:4].astype(np.float32) / 255.0
    dst_a = dome_rgba[..., 3:4].astype(np.float32) / 255.0
    out_a = src_a + dst_a * (1.0 - src_a)
    safe_a = np.where(out_a > 1e-5, out_a, 1.0)
    out_rgb = (
        extended[..., :3].astype(np.float32) * src_a
        + dome_rgba[..., :3].astype(np.float32) * dst_a * (1.0 - src_a)
    ) / safe_a
    merged = np.zeros_like(extended)
    merged[..., :3] = np.clip(np.rint(out_rgb), 0, 255).astype(np.uint8)
    merged[..., 3] = np.clip(np.rint(out_a[..., 0] * 255.0), 0, 255).astype(np.uint8)

    if pelvis_cover_mask is not None and canvas_size is not None:
        added_mask = (merged[..., 3] > 20) & (extended[..., 3] <= 20)
        leaked_px = int((added_mask & (~safe_cover)).sum())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(merged, "RGBA").save(out_path)
    new_rect = {
        "left": leg_rect["left"],
        "top": new_top,
        "width": leg_rect["width"],
        "height": leg_rect["height"] + extra_px * scale_y,
    }
    return new_rect, (w, out_h), leaked_px


def _seal_back_hair_image(
    hair_path: Path,
    hair_rect: dict,
    face_rect: dict,
    out_path: Path,
) -> bool:
    """Fill internal holes & temple cutouts inside back hair strictly INSIDE its outer hull."""
    with Image.open(hair_path) as raw:
        hair = np.array(raw.convert("RGBA"))
    h, w = hair.shape[:2]
    if h < 16 or w < 16:
        return False

    alpha = hair[..., 3]
    solid = alpha > 90
    if not solid.any():
        return False

    # Compute the outer convex hull of the existing back hair and erode it slightly
    # so sealing NEVER paints outside the artist's drawn hair silhouette.
    ys, xs = np.nonzero(solid)
    pts = np.stack([xs, ys], axis=1).astype(np.int32)
    hull = cv2.convexHull(pts)
    hull_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(hull_mask, hull, 1)
    safe_envelope = cv2.erode(hull_mask, np.ones((5, 5), np.uint8)) > 0

    sx = w / max(hair_rect["width"], 1e-4)
    sy = h / max(hair_rect["height"], 1e-4)
    fl = (face_rect["left"] - hair_rect["left"]) * sx
    ft = (face_rect["top"] - hair_rect["top"]) * sy
    fw = face_rect["width"] * sx
    fh = face_rect["height"] * sy

    # Conservative interior head-cap ellipse tucked well inside face width (0.48 * fw).
    cx = fl + fw * 0.5
    cy = ft + fh * 0.48
    rx = fw * 0.48
    ry = fh * 0.52
    yy, xx = np.indices((h, w))
    head_cap = (
        ((xx - cx) / max(4.0, rx)) ** 2 + ((yy - cy) / max(4.0, ry)) ** 2 <= 1.0
    ) & safe_envelope

    k = max(5, round(fw * 0.14) | 1)
    closed = (
        cv2.morphologyEx(solid.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)) > 0
    ) & safe_envelope
    fill_mask = (head_cap | (closed & (yy < ft + fh * 2.2))) & (~solid)
    if int(fill_mask.sum()) < 24:
        return False

    near_head = solid & (yy >= max(0, int(ft - fh * 0.3))) & (yy <= min(h, int(ft + fh * 1.5)))
    sample_pixels = hair[near_head, :3] if int(near_head.sum()) >= 32 else hair[solid, :3]
    fill_rgb = np.percentile(sample_pixels, 30, axis=0).astype(np.uint8)

    fill_full = (fill_mask | solid).astype(np.uint8)
    dist = cv2.distanceTransform(fill_full, cv2.DIST_L2, 5)
    soft_alpha = np.clip(dist / 2.5, 0.0, 1.0)

    backing = np.zeros_like(hair)
    backing[..., :3] = fill_rgb
    backing[..., 3] = np.rint(soft_alpha * 255.0).astype(np.uint8)

    src_a = hair[..., 3:4].astype(np.float32) / 255.0
    dst_a = backing[..., 3:4].astype(np.float32) / 255.0
    out_a = src_a + dst_a * (1.0 - src_a)
    safe_a = np.where(out_a > 1e-5, out_a, 1.0)
    out_rgb = (
        hair[..., :3].astype(np.float32) * src_a
        + backing[..., :3].astype(np.float32) * dst_a * (1.0 - src_a)
    ) / safe_a
    merged = np.zeros_like(hair)
    merged[..., :3] = np.clip(np.rint(out_rgb), 0, 255).astype(np.uint8)
    merged[..., 3] = np.clip(np.rint(out_a[..., 0] * 255.0), 0, 255).astype(np.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(merged, "RGBA").save(out_path)
    return True


def _seal_cavity_aperture(source: Path, output: Path):
    """Back an upper tooth cut through a thin, painted mouth border.

    Require a broad run of *double* alpha crossings above a solid cavity.
    A concave upper lip, a fine smile or a mouth without a tooth cut must
    keep its own silhouette. Only the compiler copy receives the backing.
    """
    with Image.open(source) as raw:
        pixels = np.array(raw.convert("RGBA"))
    opaque = pixels[..., 3] >= 128
    y, x = np.nonzero(opaque)
    if len(x) < 100:
        return None
    w, h = np.ptp(x) + 1, np.ptp(y) + 1
    if w < 20 or h < 10 or h < 0.15 * w:
        return None
    first = np.argmax(opaque, axis=0)
    # Locate the actual cavity below the opening. Do not fill a notch
    # off one corner of the drawn lips or the outside of the silhouette.
    roof = y.min() + int(h * 0.30)
    yy, xx = np.indices(opaque.shape)
    interior = (xx > x.min() + w * 0.14) & (xx < x.max() - w * 0.14)
    upper = interior & (yy < roof) & (yy >= first)
    gaps = upper & ~opaque & opaque[roof][None, :]
    split = np.count_nonzero(gaps.sum(0) > h * 0.028)
    if split < w * 0.12:
        return None
    # Estimate the missing bridge where the cut ran out through the top
    # edge. Only span the interval already supported on both sides.
    valid = np.flatnonzero(opaque[roof] & (first < y.min() + 0.09 * h))
    if len(valid) < w * 0.15:
        return None
    predicted = np.interp(xx[0], valid, first[valid])
    gap = (xx > valid[0]) & (xx < valid[-1]) & interior & (yy >= predicted)
    mask = (gaps | (gap & (yy < first))) & (yy < roof) & opaque[roof][None, :]
    if not mask.any() or mask.sum() > 0.12 * len(x):
        return None
    sample = opaque & (yy >= roof) & (yy < roof + 0.13 * h) & interior
    if not sample.any():
        return None
    pigment = np.median(pixels[sample, :3], axis=0)
    # Preserve existing antialiasing against the newly backed cavity.
    weight = pixels[mask, 3:4].astype(float) / 255
    pixels[mask, :3] = np.rint(pixels[mask, :3] * weight + pigment * (1 - weight)).astype(np.uint8)
    pixels[mask, 3] = 255
    Image.fromarray(pixels).save(output)
    return {"interrupted_columns": int(split), "backed_pixels": int(mask.sum())}


def _extract_open_lips_from_expression(
    asset_dir: Path,
    mouth_open: dict,
    face: dict,
    sealed_dir: Path,
) -> tuple[dict, dict] | None:
    """Extract high-res painted open upper/lower lips directly from NB3 expression.png.

    Avoids losing the lower lip when thin closed-lip slivers are discarded, while
    matching the exact open-mouth aperture curvature with soft feathered blending.
    """
    gen_dir = asset_dir.parent / "work" / "generation"
    expr_path = gen_dir / "expression" / "expression.png"
    head_path = gen_dir / "head.png"
    if not (expr_path.is_file() and head_path.is_file()):
        return None
    # Check micro/head crop geometry from generation metadata or infer via face/head ratio.
    # Use the actual mouth_open rect & expression crop alignment via face skin comparison.
    with (
        Image.open(expr_path) as raw_e,
        Image.open(asset_dir / mouth_open["image"]["path"]) as raw_m,
    ):
        expr = np.array(raw_e.convert("RGBA"))
        cavity = np.array(raw_m.convert("RGBA"))
    with Image.open(asset_dir / face["image"]["path"]) as raw_f:
        face_im = raw_f.convert("RGBA")

    # Find exact head crop box from generation checkpoint if recorded, otherwise skip safely.
    head_meta = gen_dir / "head.json"
    if head_meta.is_file():
        import json

        crop_box = json.loads(head_meta.read_text()).get("box")
    else:
        macro_face = gen_dir / "macro" / "layer3.png"
        canvas_path = gen_dir / "canvas.png"
        if not (macro_face.is_file() and canvas_path.is_file()):
            return None
        with Image.open(macro_face) as mf, Image.open(canvas_path) as cv_im:
            macro_w, macro_h = mf.size
            canvas_w, canvas_h = cv_im.size
            mf_box = Image.fromarray(clean_alpha_haze(np.array(mf.convert("RGBA")))).getbbox()
        if not mf_box:
            return None
        l, t, r, b = mf_box
        side = max(64, round(max(r - l, b - t) * 1.85))
        cx, cy = (l + r) // 2, (t + b) // 2
        msx, msy = canvas_w / max(macro_w, 1), canvas_h / max(macro_h, 1)
        native_side = max(1, round(side * min(msx, msy)))
        hl = round((cx - side // 2) * msx)
        ht = round((cy - side // 2) * msy)
        crop_box = [hl, ht, native_side, native_side]

    if not crop_box or len(crop_box) != 4:
        return None
    hx, hy, hw, hh = crop_box
    ew, eh = expr.shape[1], expr.shape[0]
    sx, sy = ew / max(hw, 1e-4), eh / max(hh, 1e-4)

    # Expand around mouth_open rect to include full upper and lower painted lip vermilion.
    mr = mouth_open["rect"]
    pad_x = mr["width"] * 0.22
    pad_top = mr["height"] * 0.55
    pad_bot = mr["height"] * 0.85
    rl = mr["left"] - pad_x
    rt = mr["top"] - pad_top
    rw = mr["width"] + 2 * pad_x
    rh = mr["height"] + pad_top + pad_bot

    ex0, ey0 = max(0, round((rl - hx) * sx)), max(0, round((rt - hy) * sy))
    ex1, ey1 = min(ew, round((rl + rw - hx) * sx)), min(eh, round((rt + rh - hy) * sy))
    if ex1 - ex0 < 16 or ey1 - ey0 < 14:
        return None

    patch = expr[ey0:ey1, ex0:ex1].copy()
    ph, pw = patch.shape[:2]
    actual_rect = {
        "left": hx + ex0 / sx,
        "top": hy + ey0 / sy,
        "width": pw / sx,
        "height": ph / sy,
    }

    # Sample matching clean face skin onto the same patch grid.
    fr = face["rect"]
    fx_s, fy_s = face_im.width / max(fr["width"], 1e-4), face_im.height / max(fr["height"], 1e-4)
    face_quad = (
        (actual_rect["left"] - fr["left"]) * fx_s,
        (actual_rect["top"] - fr["top"]) * fy_s,
        (actual_rect["left"] + actual_rect["width"] - fr["left"]) * fx_s,
        (actual_rect["top"] + actual_rect["height"] - fr["top"]) * fy_s,
    )
    skin_patch = np.array(
        face_im.transform((pw, ph), Image.Transform.EXTENT, face_quad, Image.Resampling.BILINEAR)
    )

    # Project existing mouth_open alpha into this patch grid so lips sit cleanly outside cavity.
    cav_pil = Image.fromarray(cavity, "RGBA")
    mx_s, my_s = cav_pil.width / max(mr["width"], 1e-4), cav_pil.height / max(mr["height"], 1e-4)
    cav_quad = (
        (actual_rect["left"] - mr["left"]) * mx_s,
        (actual_rect["top"] - mr["top"]) * my_s,
        (actual_rect["left"] + actual_rect["width"] - mr["left"]) * mx_s,
        (actual_rect["top"] + actual_rect["height"] - mr["top"]) * my_s,
    )
    cav_patch = np.array(
        cav_pil.transform((pw, ph), Image.Transform.EXTENT, cav_quad, Image.Resampling.BILINEAR)
    )
    cav_mask = cav_patch[..., 3] > 60
    if int(cav_mask.sum()) < 24:
        return None

    # Compute Lab color difference from clean skin to isolate rich lip vermilion around the cavity.
    p_lab = cv2.cvtColor(patch[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    s_lab = cv2.cvtColor(skin_patch[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    delta_chroma = np.linalg.norm(p_lab[..., 1:] - s_lab[..., 1:], axis=2)
    delta_full = np.linalg.norm(p_lab - s_lab, axis=2)
    # Lip vermilion has noticeable warmth/color shift vs surrounding cheek/chin skin.
    # Fill internal holes (e.g. glossy specular highlights on the center of the lower lip).
    lip_raw = (patch[..., 3] > 180) & ((delta_chroma > 11.0) | (delta_full > 22.0))
    lip_filled = binary_fill_holes(lip_raw | cav_mask)
    lip_paint = lip_filled & (~cav_mask) & (patch[..., 3] > 180)

    # Restrict strictly to the rim band closely hugging the mouth cavity.
    ring_rad = max(5, round(ph * 0.28)) | 1
    near_cavity = cv2.dilate(cav_mask.astype(np.uint8), np.ones((ring_rad, ring_rad), np.uint8)) > 0
    lip_paint &= near_cavity

    # Split vertically along the cavity's per-column vertical midline into upper & lower open lips.
    cav_cols = np.flatnonzero(cav_mask.any(axis=0))
    if cav_cols.size < 6:
        return None
    cav_top = cav_mask[:, cav_cols].argmax(axis=0).astype(float)
    cav_bot = (ph - 1 - cav_mask[::-1, cav_cols].argmax(axis=0)).astype(float)
    mid_y = np.interp(np.arange(pw), cav_cols, 0.45 * cav_top + 0.55 * cav_bot)
    yy = np.arange(ph)[:, None]

    # Extend each lip 2px inward under the cavity rim so there is zero hairline crack.
    cav_inner = cv2.erode(cav_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    upper_raw = (lip_paint | (cav_mask & ~cav_inner)) & (yy < mid_y[None, :])
    lower_raw = (lip_paint | (cav_mask & ~cav_inner)) & (yy >= mid_y[None, :])

    # Keep only lip pigment with sufficient vertical presence.
    if int((lip_paint & (yy >= mid_y[None, :])).sum()) < 40:
        return None

    rel_prefix = sealed_dir.relative_to(asset_dir).as_posix()
    built = []
    for lip_id, label, role_tag, mask in (
        ("upper_lip_open", "Upper Lip", "upperlip", upper_raw),
        ("lower_lip_open", "Lower Lip", "lowerlip", lower_raw),
    ):
        # Clean stray specks and softly feather the outer lip boundary into the skin.
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        clean = np.zeros_like(mask)
        for ci in range(1, n_cc):
            if stats[ci, cv2.CC_STAT_AREA] >= 12:
                clean |= labels == ci
        if not clean.any():
            return None
        dist = cv2.distanceTransform(clean.astype(np.uint8), cv2.DIST_L2, 5)
        feather = np.clip(dist / 2.2, 0.0, 1.0)
        # Keep the cavity-facing rim crisp while feathering outer skin transition smoothly.
        lip_rgba = patch.copy()
        lip_rgba[..., 3] = np.rint(lip_rgba[..., 3].astype(np.float32) * feather).astype(np.uint8)
        lip_rgba[lip_rgba[..., 3] == 0] = 0
        box = Image.fromarray(lip_rgba, "RGBA").getbbox()
        if not box:
            return None
        bx0, by0, bx1, by1 = box
        if by1 - by0 < 8:
            return None
        cropped = lip_rgba[by0:by1, bx0:bx1]
        out_png = sealed_dir / f"{lip_id}.png"
        out_png.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(cropped, "RGBA").save(out_png)
        built.append(
            {
                "id": lip_id,
                "name": label,
                "group": "Head/Mouth",
                "tags": ["mouth", "open", role_tag],
                "image": {
                    "path": f"{rel_prefix}/{out_png.name}",
                    "width": int(bx1 - bx0),
                    "height": int(by1 - by0),
                },
                "rect": {
                    "left": actual_rect["left"] + bx0 / sx,
                    "top": actual_rect["top"] + by0 / sy,
                    "width": (bx1 - bx0) / sx,
                    "height": (by1 - by0) / sy,
                },
            }
        )
    return built[0], built[1]


def _is_fragmented_forehead_wisp(layer: dict, asset_dir: Path) -> bool:
    if layer.get("id") != "forehead_wisps":
        return False
    img_path = asset_dir / layer["image"]["path"]
    if not img_path.is_file():
        return False
    with Image.open(img_path) as raw:
        alpha = np.array(raw.convert("RGBA"))[..., 3] > 80
    if alpha.size == 0:
        return True
    fill_ratio = float(alpha.mean())
    num_labels, _ = cv2.connectedComponents(alpha.astype(np.uint8))
    return fill_ratio < 0.18 and num_labels >= 5


def _is_thin_lip_sliver(layer: dict) -> bool:
    tags = set(layer.get("tags", []))
    if not ({"mouth", "open"} <= tags and ({"upperlip", "lowerlip"} & tags)):
        return False
    return layer["image"]["height"] < 12


def _is_forehead_center_jewel(layer: dict, face_rect: dict) -> bool:
    tags = set(layer.get("tags", []))
    if "headwear" not in tags or layer.get("variant"):
        return False
    rect = layer["rect"]
    cx = rect["left"] + rect["width"] * 0.5
    cy = rect["top"] + rect["height"] * 0.5
    face_cx = face_rect["left"] + face_rect["width"] * 0.5
    in_x = abs(cx - face_cx) <= face_rect["width"] * 0.16
    in_y = (
        face_rect["top"] + face_rect["height"] * 0.10
        <= cy
        <= face_rect["top"] + face_rect["height"] * 0.52
    )
    small = (
        rect["width"] <= face_rect["width"] * 0.55 and rect["height"] <= face_rect["height"] * 0.45
    )
    return in_x and in_y and small


def prepare_compiler_layers(
    layers: list[dict],
    asset_dir: Path,
    sealed_dir: Path,
) -> tuple[list[dict], dict]:
    """Return a clean, underpaint-sealed copy of `layers` ready for PSD2Live compilation."""
    result = [copy.deepcopy(layer) for layer in layers]
    report = {
        "neck_extended": False,
        "thighs_extended": [],
        "thigh_extension_leaked_px": 0,
        "back_hair_sealed": False,
        "retagged_forehead_details": [],
        "dropped_fragments": [],
        "dropped_thin_lips": [],
        "restored_open_lips": False,
    }
    face = next(
        (row for row in result if row.get("tags") == ["face"] and not row.get("reference")),
        None,
    )
    if not face:
        return result, report
    face_rect = face["rect"]

    # 1. Drop sparse forehead wisps and ultra-thin closed-lip slivers.
    has_thin_lip = any(_is_thin_lip_sliver(row) for row in result if not row.get("reference"))
    filtered = []
    for row in result:
        if row.get("reference"):
            filtered.append(row)
            continue
        if _is_fragmented_forehead_wisp(row, asset_dir):
            report["dropped_fragments"].append(row.get("id") or row.get("name"))
            continue
        if (
            has_thin_lip
            and ({"mouth", "open"} <= set(row.get("tags", [])))
            and ({"upperlip", "lowerlip"} & set(row.get("tags", [])))
        ):
            report["dropped_thin_lips"].append(row.get("id") or row.get("name"))
            continue
        filtered.append(row)
    result = filtered

    # 2. If split lips were dropped (or absent), restore painted open upper/lower lips
    # directly from NB3 expression.png so open mouth keeps full, lush lower & upper lips.
    mouth_open = next(
        (r for r in result if r.get("tags") == ["mouth", "open"] and not r.get("reference")),
        None,
    )
    has_open_lips = any(
        ({"mouth", "open"} <= set(r.get("tags", [])))
        and ({"upperlip", "lowerlip"} & set(r.get("tags", [])))
        for r in result
        if not r.get("reference")
    )
    if (
        mouth_open
        and not has_open_lips
        and not mouth_open.get("variant")
        and any("teeth" in row.get("tags", ()) and not row.get("reference") for row in result)
    ):
        backing = sealed_dir / "cavity-backed.png"
        if sealed := _seal_cavity_aperture(asset_dir / mouth_open["image"]["path"], backing):
            mouth_open["image"]["path"] = backing.relative_to(asset_dir).as_posix()
            report["cavity_backing"] = sealed
    if mouth_open and not has_open_lips:
        extracted = _extract_open_lips_from_expression(asset_dir, mouth_open, face, sealed_dir)
        if extracted:
            upper_lip, lower_lip = extracted
            # Insert right after closed_lip / mouth_open in Head/Mouth
            mouth_indices = [
                i
                for i, r in enumerate(result)
                if "mouth" in r.get("tags", []) and not r.get("reference")
            ]
            pos = max(mouth_indices) + 1 if mouth_indices else len(result)
            result = result[:pos] + [upper_lip, lower_lip] + result[pos:]
            report["restored_open_lips"] = True

    # 3. Align forehead-center jewelry to the face cross-axis (`face detail`).
    forehead_details = []
    remaining = []
    for row in result:
        if not row.get("reference") and _is_forehead_center_jewel(row, face_rect):
            row["tags"] = ["face", "detail"]
            report["retagged_forehead_details"].append(row.get("id") or row.get("name"))
            forehead_details.append(row)
        else:
            remaining.append(row)
    if forehead_details:
        insert_after = next(
            (
                i
                for i, r in enumerate(remaining)
                if r.get("tags") == ["nose"] and not r.get("reference")
            ),
            next(
                i
                for i, r in enumerate(remaining)
                if r.get("tags") == ["face"] and not r.get("reference")
            ),
        )
        result = remaining[: insert_after + 1] + forehead_details + remaining[insert_after + 1 :]

    # 4. Build a strict pelvis/garment opaque cover mask (only layers painted ABOVE the legs)
    # eroded inward by 5px to leave a margin for the neutral overlap.
    leg_indices = [
        i
        for i, r in enumerate(result)
        if not r.get("reference")
        and not r.get("variant")
        and "leg" in set(r.get("tags", []))
        and ({"left", "right"} & set(r.get("tags", [])))
    ]
    pelvis_layers = [
        r
        for i, r in enumerate(result)
        if leg_indices
        and i > max(leg_indices)
        and not r.get("reference")
        and not r.get("variant")
        and ({"bottom", "top"} & set(r.get("tags", [])))
        and "ribbon" not in set(r.get("tags", []))
    ]
    pelvis_top = min((r["rect"]["top"] for r in pelvis_layers), default=0.0)
    pelvis_cover_mask: np.ndarray | None = None
    canvas_size: tuple[int, int] | None = None
    if pelvis_layers:
        cw = max(1, round(max(r["rect"]["left"] + r["rect"]["width"] for r in result)))
        ch = max(1, round(max(r["rect"]["top"] + r["rect"]["height"] for r in result)))
        canvas_size = (cw, ch)
        cover = np.zeros((ch, cw), dtype=np.uint8)
        for pr in pelvis_layers:
            p_path = asset_dir / pr["image"]["path"]
            if not p_path.is_file():
                continue
            rc = pr["rect"]
            rw, rh = max(1, round(rc["width"])), max(1, round(rc["height"]))
            with Image.open(p_path) as pim:
                pa = np.array(
                    pim.convert("RGBA").getchannel("A").resize((rw, rh), Image.Resampling.BILINEAR)
                )
            x0, y0 = round(rc["left"]), round(rc["top"])
            sx0, sy0 = max(0, -x0), max(0, -y0)
            dx0, dy0 = max(0, x0), max(0, y0)
            dx1, dy1 = min(cw, x0 + rw), min(ch, y0 + rh)
            if dx1 > dx0 and dy1 > dy0:
                cover[dy0:dy1, dx0:dx1] = np.maximum(
                    cover[dy0:dy1, dx0:dx1],
                    (pa[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)] > 190).astype(np.uint8),
                )
        pelvis_cover_mask = cv2.erode(cover, np.ones((11, 11), np.uint8)) > 0

    # 5. Extend neck, upper thighs (strictly inside pelvis cover), and seal back-hair cavities.
    rel_prefix = sealed_dir.relative_to(asset_dir).as_posix()
    for row in result:
        if row.get("reference") or row.get("variant"):
            continue
        tags = set(row.get("tags", []))
        if tags == {"neck"}:
            out_png = sealed_dir / f"{row.get('id', 'neck')}_sealed.png"
            extended = _extend_neck_image(
                asset_dir / row["image"]["path"], row["rect"], face_rect, out_png
            )
            if extended:
                new_rect, (nw, nh) = extended
                row["rect"] = new_rect
                row["image"] = {"path": f"{rel_prefix}/{out_png.name}", "width": nw, "height": nh}
                report["neck_extended"] = True
        elif "leg" in tags and ({"left", "right"} & tags):
            out_png = sealed_dir / f"{row.get('id', 'leg')}_sealed.png"
            extended = _extend_thigh_image(
                asset_dir / row["image"]["path"],
                row["rect"],
                pelvis_top,
                pelvis_cover_mask,
                canvas_size,
                out_png,
            )
            if extended:
                new_rect, (nw, nh), leaked = extended
                row["rect"] = new_rect
                row["image"] = {"path": f"{rel_prefix}/{out_png.name}", "width": nw, "height": nh}
                report["thighs_extended"].append(row.get("id") or row.get("name"))
                report["thigh_extension_leaked_px"] += leaked
        elif tags == {"hair", "back"} and not report["back_hair_sealed"]:
            if (asset_dir / "hair-flow.json").is_file():
                # A registered complete plate already has independent paint
                # under each overlap. Closing its curls adds a flat halo.
                report["back_hair_source"] = "registered_plates"
                continue
            out_png = sealed_dir / f"{row.get('id', 'underhair')}_sealed.png"
            if _seal_back_hair_image(
                asset_dir / row["image"]["path"], row["rect"], face_rect, out_png
            ):
                row["image"]["path"] = f"{rel_prefix}/{out_png.name}"
                report["back_hair_sealed"] = True

    return result, report
