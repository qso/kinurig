"""Recover the visible brush strokes of an eye while keeping the iris and eyelids independent."""

import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from ..models.schemas import LayoutManifest
from ..packaging.layout_manifest import write_layout_manifest
from ..packaging.psd_builder import visible_in_neutral_pose


def _sample(image, rect, box, scale):
    x, y, right, bottom = box
    ox, oy, width, height = rect
    sx, sy = image.width / width, image.height / height
    return image.convert("RGBA").transform(
        ((right - x) * scale, (bottom - y) * scale),
        Image.Transform.AFFINE,
        (sx / scale, 0, (x - ox) * sx, 0, sy / scale, (y - oy) * sy),
        resample=Image.Resampling.BICUBIC,
    )


def _plate(root, row, box, scale):
    r = row.rect
    with Image.open(root / row.image.path) as material:
        return np.array(_sample(material, (r.left, r.top, r.width, r.height), box, scale))


def _over(base, plate):
    alpha = plate[..., 3:4].astype(np.float32) / 255
    return base * (1 - alpha) + plate[..., :3] * alpha


def _write(root, row, paint, box, scale):
    im = Image.fromarray(paint)
    if not (bb := im.getchannel("A").getbbox()):
        return False
    x, y, r, b = (
        bb[0] // scale,
        bb[1] // scale,
        (bb[2] + scale - 1) // scale,
        (bb[3] + scale - 1) // scale,
    )
    im = im.crop((x * scale, y * scale, r * scale, b * scale))
    im.save(root / row.image.path)
    row.rect.left, row.rect.top = box[0] + x, box[1] + y
    row.rect.width, row.rect.height = r - x, b - y
    row.image.width, row.image.height = im.size
    return True


def _aperture(white, width):
    a = white[..., 3] > 80
    xx = np.arange(a.shape[1])
    valid = a.any(axis=0)
    if valid.sum() < width * 0.35:
        return None
    top = a.argmax(axis=0)[valid]
    bot = (a.shape[0] - 1 - np.flipud(a).argmax(axis=0))[valid]
    span = xx[valid]
    return (
        gaussian_filter1d(np.interp(xx, span, top), max(0.7, width * 0.014)),
        gaussian_filter1d(np.interp(xx, span, bot), max(0.7, width * 0.014)),
        span[0],
        span[-1],
    )


def _extract(target, base, amount, region):
    # The least possible alpha keeps composite RGB representable without importing
    # pale skin into a translucent eyebrow/line that later moves over darker skin.
    delta = target - base
    needed = np.max(
        np.where(delta < 0, -delta / np.maximum(1, base), delta / np.maximum(1, 255 - base)), axis=2
    )
    region = np.clip(region, 0, 1)
    support = np.clip(2.7 * region, 0, 1)
    alpha = np.maximum(np.minimum(amount, 1) * region, needed * support)
    rgb = base + delta * support[..., None] / np.maximum(alpha[..., None], 1 / 255)
    rgba = np.uint8(np.clip(np.rint(np.dstack((rgb, alpha * 255))), 0, 255))
    rgba[rgba[..., 3] < 2] = 0
    return rgba


def _complete_stroke(paint, foreground, ridge, width, horizontal):
    """Continue an eyelid or brow underneath an overlying strand with its own paint."""
    yy = np.arange(paint.shape[0])[:, None]
    nearby = abs(yy - ridge) < 0.055 * width
    blocked = np.sum(foreground * nearby, axis=0) / np.maximum(1, nearby.sum(0))
    anchors = np.flatnonzero(((paint[..., 3] > 65) & nearby).sum(0) > width * 0.018)
    anchors = anchors[blocked[anchors] < 0.32]
    if not len(anchors):
        return paint
    source = paint.copy()
    for x in np.flatnonzero((blocked > 0.15) & (horizontal > 0.15)):
        j = anchors[np.argmin(abs(anchors - x))]
        distance = abs(j - x)
        if distance == 0 or distance > width * 0.24:
            continue
        stroke = np.roll(source[:, j], round(ridge[x] - ridge[j]), axis=0)
        alpha = stroke[:, 3] * (1 - distance / (width * 0.27)) * foreground[:, x]
        take = alpha > paint[:, x, 3]
        paint[take, x, :3] = stroke[take, :3]
        paint[take, x, 3] = alpha[take]
    return paint


def _brow_under_hair(paint, dark, fore, ridge, width, u):
    # In brush-local coordinates each horizontal row follows the arch. Interpolate a
    # covered column from this same strand of eyebrow, never from the hair crossing it.
    rows, cols = dark.shape
    xx = np.arange(cols)
    yy = np.arange(rows)[:, None]
    center = round(np.median(ridge))
    offsets = np.rint(ridge - center).astype(int)
    aligned = np.clip(yy + offsets, 0, rows - 1)
    pigment = paint[aligned, xx].astype(np.float32) / 255
    pigment[..., :3] *= pigment[..., 3:4]
    occlusion = fore[aligned, xx]
    outer = abs(yy - center) > 0.115 * width
    narrow = abs(yy - center) < 0.077 * width
    obstructed = ((occlusion > 0.21) & narrow).sum(0) / max(1, narrow.sum())
    # A hair crosses the line normal to the brow and carries its dark edge beyond
    # the stroke. Hair uncaptured by the model must not be printed onto the brow.
    crossing = np.any(outer & (abs(yy - center) < 0.20 * width) & (dark[aligned, xx] > 48), axis=0)
    fraction = u[0]
    within = abs(fraction) < 0.76
    good = within & (obstructed < 0.18) & ~crossing
    if good.sum() < width * 0.16:
        good = within & (obstructed < 0.25)
    if good.sum() < width * 0.11:
        return paint
    xgood = xx[good]
    # Hair can pull the measured centre up or down. A tangent inferred from exposed
    # brow pigment completes the hidden arch without copying that detour into the skin.
    has_ink = np.max(pigment[..., 3] * narrow, axis=0) > 0.24
    trusted = good & has_ink
    model = gaussian_filter1d(ridge, max(2.0, width * 0.12))
    if trusted.sum() >= width * 0.14:
        for _ in range(2):
            coef = np.polyfit(fraction[trusted], ridge[trusted], 2)
            lo, hi = min(fraction[trusted]), max(fraction[trusted])
            model = np.polyval(coef, np.clip(fraction, lo - 0.15, hi + 0.15))
            valid = trusted & (abs(model - ridge) < width * 0.055)
            if valid.sum() < width * 0.12:
                break
            trusted = valid
    smooth = gaussian_filter1d(model, max(2, width * 0.06))
    ridge = np.where(obstructed > 0.2, smooth, ridge)
    offsets = np.rint(ridge - center).astype(int)
    aligned = np.clip(yy + offsets, 0, rows - 1)
    pigment = paint[aligned, xx].astype(np.float32) / 255
    pigment[..., :3] *= pigment[..., 3:4]
    filled = pigment.copy()
    for y in np.flatnonzero(abs(np.arange(rows) - center) < 0.18 * width):
        for c in range(4):
            repaired = np.interp(xx, xgood, pigment[y, good, c])
            filled[y, :, c] = gaussian_filter1d(repaired, max(0.7, 0.014 * width))
    weight = np.clip((obstructed - 0.07) / 0.4, 0, 1)
    weight = np.maximum(weight, crossing.astype(float))
    weight = gaussian_filter1d(weight, max(1.0, width * 0.009))
    nearest = np.min(abs(xx[:, None] - xgood[None, :]), axis=1)
    taper = np.clip(1 - (nearest / width - 0.07) / 0.26, 0, 1)
    lateral = np.clip((0.78 - abs(fraction)) / 0.12, 0, 1)
    blend = (
        weight[None, :, None] * np.clip((0.17 - abs(yy - center) / width) / 0.04, 0, 1)[..., None]
    )
    result = (1 - blend) * pigment + blend * filled * taper[None, :, None] * lateral[None, :, None]
    a = result[..., 3:4]
    result[..., :3] /= np.maximum(a, 1 / 255)
    raw = np.uint8(np.clip(np.rint(result * 255), 0, 255))
    return raw[np.clip(yy - offsets, 0, rows - 1), xx]


def _closed_lid(expression, base, clean, top, bottom, width, u, fore, valid):
    """The complete closed variant supplies both the soft painted lid and its ink seam."""
    yy, xx = np.indices(u.shape, dtype=np.float32)
    target = expression[..., :3].astype(np.float32)
    free = (1 - fore) * valid * (expression[..., 3] > 200)
    darkness = (clean - target).mean(axis=2)
    center = (top + bottom) * 0.5
    inner = np.abs(u) < 0.57
    belt = np.exp(-(((yy - center) / (0.23 * width)) ** 4))

    def stroke_weights(pigment):
        ink = np.maximum(pigment - 20, 0) * belt * free * inner
        ink *= np.clip((ink - ink.max(0) * 0.48) / 25, 0, 1)
        mass = ink.sum(0)
        return ink, mass, mass > width * 0.64

    weight, mass, good = stroke_weights(darkness)
    if good.sum() < 0.31 * width:
        # A gold or pale lash on dark skin need not be darker than its substrate.
        # Measure the actual reflected pigment direction in the closed expression.
        delta = target - clean
        strength = np.linalg.norm(delta, axis=2)
        family = inner & (belt > 0.35) & (free > 0.5)
        if not family.any():
            return None
        strong = family & (strength > max(32, np.percentile(strength[family], 84) - 1))
        if strong.sum() < width * 0.24:
            return None
        vector = np.median(delta[strong], axis=0)
        length = np.linalg.norm(vector)
        if length < 32:
            return None
        darkness = delta @ (vector / length)
        weight, mass, good = stroke_weights(darkness)
        if good.sum() < 0.31 * width:
            return None
    ridge = (weight * yy).sum(0) / np.maximum(mass, 0.01)
    xx = (np.arange(len(mass)) - np.median(np.nonzero(good))) / width
    for _ in range(2):
        coeff = np.polyfit(xx[good], ridge[good], 2, w=np.sqrt(mass[good]))
        curve = np.polyval(coeff, np.clip(xx, -0.67, 0.67))
        good &= abs(ridge - curve) < 0.085 * width
        if good.sum() < width * 0.22:
            return None
    horizontal = np.clip((0.75 - np.abs(u)) / 0.13, 0, 1)
    eye_ink = np.clip((0.15 - np.abs(yy - curve) / width) / 0.065, 0, 1)
    skin_cover = np.clip(((yy - top) / width + 0.18) / 0.14, 0, 1) * np.clip(
        (0.16 - (yy - bottom) / width) / 0.13, 0, 1
    )
    # A blink paints over the hollow, blank orbital plate. The visible skin and lid stay
    # together on this closed-only mesh, including the crease, lower lid and fine lashes.
    paint = _extract(
        target,
        base,
        np.maximum(skin_cover, np.clip(darkness / 80, 0, 1) * eye_ink),
        horizontal * np.maximum(skin_cover, eye_ink) * np.clip((0.95 - fore) / 0.58, 0, 1) * valid,
    )
    return _complete_stroke(paint, fore, curve, width, horizontal[0])


def _repaint_side(root, layout, group, ref, skin, donor, wisps, expression, box, scale):
    rows = list(layout.layers)
    selections = {
        namespace: next((r for r in group if namespace in (r.id or "").split("_")), None)
        for namespace in ("eyewhite", "eyebrow", "eyelash", "iris")
    }
    upper = next(
        (r for r in group if "lash" in r.tags and "lower" not in r.tags and "closed" not in r.tags),
        None,
    )
    lower = next(
        (r for r in group if {"lash", "lower"} <= set(r.tags) and "closed" not in r.tags), None
    )
    white, brow = selections["eyewhite"], selections["eyebrow"]
    if not white or not upper or not brow:
        return {}
    target = ref[..., :3].astype(np.float32)
    clean = donor[..., :3].astype(np.float32)
    base_skin = skin[..., :3].astype(np.float32)
    # A faint patch from an older micro pass can leave a white bite at the corner
    # on blinking. Replace only that orbital patch with registered eyeless paint.
    white_px = float(white.rect.width) * scale
    aperture = _aperture(_plate(root, white, box, scale), white_px)
    if aperture is None:
        return {}
    top, bot, left, right = aperture
    yy, xx = np.indices(target.shape[:2], dtype=np.float32)
    mid = (right + left) / 2
    u = (xx - mid) / white_px
    inside = np.clip((1.04 - np.abs(u)) / 0.20, 0, 1)
    valid = (donor[..., 3] > 205) & (skin[..., 3] > 220) & (ref[..., 3] > 180)
    base_skin = np.where(valid[..., None], base_skin, clean)
    # Reconstruct the complete, uncontaminated substrate when an eyelid or iris
    # moves away. It remains registered to the existing face, at the original density.
    vertical = np.exp(-(((yy - (top + bot)[None, :] * 0.5) / (white_px * 0.38)) ** 6))
    mix = (np.maximum(base_skin - clean, 0).max(2) - 9) / 25
    mix = np.clip(mix, 0, 1) * inside * vertical * valid
    revised = base_skin + (clean - base_skin) * mix[..., None]
    brow_guide = _plate(root, brow, box, scale)
    og = brow_guide[..., 3] > 40
    if not og.any():
        return {}
    center_brow = float(np.median(yy[og]))
    forehead = np.maximum.reduce(
        [
            _plate(root, r, box, scale)[..., 3]
            for r in rows[rows.index(upper) + 1 :]
            if not r.reference
            and visible_in_neutral_pose(r)
            and set(r.tags).intersection(("hair", "headwear"))
        ]
        or [np.zeros_like(xx)]
    )
    fore = np.maximum(forehead, wisps[..., 3]).astype(np.float32) / 255
    visibility = np.clip((0.80 - fore) / 0.56, 0, 1) * valid
    dark = (clean - target).mean(2)
    contrast = np.max(np.abs(target - clean), 2)
    brow_y_prior = np.exp(-(((yy - center_brow) / (0.19 * white_px)) ** 2))
    brow_x = np.clip((0.83 - np.abs(u)) / 0.14, 0, 1)
    weight = np.maximum(dark - 10, 0) * brow_y_prior * visibility * brow_x
    weight[abs(yy - center_brow) > 0.24 * white_px] = 0
    # A thin curved band follows the author's pigment independently along each eye.
    strength = weight.max(axis=0)
    near = weight * np.clip((weight - strength[None, :] * 0.50) / 30, 0, 1)
    sums = near.sum(0)
    centers = np.divide((near * yy).sum(0), np.maximum(sums, 0.01))
    col = np.arange(len(strength))
    good = (sums > white_px * 0.5) & (strength > 14)
    if good.sum() < white_px * 0.16:
        return {}
    ridge = gaussian_filter1d(np.interp(col, col[good], centers[good]), max(0.8, white_px * 0.025))
    distance = abs(yy - ridge[None, :]) / white_px
    band = np.clip((0.135 - distance) / 0.045, 0, 1)
    signal = np.maximum(dark, contrast * 0.62)
    brow_amount = np.clip((signal - 6) / 95, 0, 1)
    brow_region = brow_x * band * visibility * np.clip((signal - 5) / 13, 0, 1)
    brow_paint = _extract(target, revised, brow_amount, brow_region)
    swatch = dark[og & (visibility > 0.55) & (np.abs(dark) > 10)]
    if swatch.size >= 10:
        # Skin highlights at the edge of a strand must not turn into white flecks
        # when an independently movable dark brow appears on another area of skin.
        direction = np.sign(np.median(swatch))
        pigment_contrast = direction * (clean - brow_paint[..., :3]).mean(2)
        cleanup = np.clip((pigment_contrast + 2) / 12, 0, 1)
        brow_paint[..., 3] = np.rint(brow_paint[..., 3] * cleanup)
    # Hair is allowed to uncover the end of the brow, but no strand or hair color
    # is copied to it. Complete its covered end with the nearest exposed stroke.
    brow_paint = _brow_under_hair(brow_paint, dark, fore, ridge, white_px, u)
    backing = revised.copy()
    for row in group:
        if row in (brow, upper, lower) or not visible_in_neutral_pose(row):
            continue
        if "eye" in row.tags:
            backing = _over(backing, _plate(root, row, box, scale))
    # At neutral, measure actual source ink against the current moving materials.
    # The body of the iris is never assigned to a lash. Leave the entire eye aperture
    # available to gaze except for the narrow waterline along each rim.
    du = (yy - top[None, :]) / white_px
    dl = (yy - bot[None, :]) / white_px
    luminance = (clean - target).mean(2)
    pig = np.maximum(luminance, contrast * 0.65)
    paint = np.clip((pig - 7) / 75, 0, 1)
    extent = np.clip((0.79 - np.abs(u)) / 0.10, 0, 1)
    top_band = np.clip((du + 0.37) / 0.09, 0, 1) * np.clip((0.052 - du) / 0.046, 0, 1)
    low_band = np.clip((dl + 0.035) / 0.040, 0, 1) * np.clip((0.235 - dl) / 0.06, 0, 1)
    # The off-white / pink edge of the lower lid is a distinct brushstroke as well.
    outside = np.maximum(np.maximum(left - xx, xx - right), 0) / white_px
    eye_range = np.clip(1 - outside / 0.21, 0, 1)
    upper_paint = _extract(
        target,
        backing,
        paint,
        top_band * extent * eye_range * visibility * np.clip((pig - 6) / 11, 0, 1),
    )
    _complete_stroke(upper_paint, fore, top, white_px, extent[0])
    proposed = {brow.id: brow_paint, upper.id: upper_paint}
    if lower:
        lower_paint = _extract(
            target,
            _over(backing, upper_paint),
            paint,
            low_band * extent * eye_range * visibility * np.clip((pig - 4) / 11, 0, 1),
        )
        proposed[lower.id] = lower_paint
    if any(p[..., 3].max() < 32 for p in proposed.values()):
        return {}
    before = base_skin.copy()
    after = revised.copy()
    witnesses = np.zeros(valid.shape, np.uint8)
    for row in group:
        if not visible_in_neutral_pose(row):
            continue
        current = _plate(root, row, box, scale)
        replacement = proposed.get(row.id, current)
        before = _over(before, current)
        after = _over(after, replacement)
        np.maximum(witnesses, np.maximum(current[..., 3], replacement[..., 3]), out=witnesses)
    witnesses = (witnesses > 60) & valid & (fore < 0.31)
    error_before = np.max(abs(before - target), axis=2)[witnesses]
    error_after = np.max(abs(after - target), axis=2)[witnesses]
    if len(error_after) < 30 or error_after.mean() >= error_before.mean() - 0.2:
        return {}
    closed = next((r for r in group if {"closed", "eye"} <= set(r.tags)), None)
    closed_ink_pixels = 0
    if closed and expression is not None:
        stroke = _closed_lid(expression, revised, clean, top, bot, white_px, u, fore, valid)
        if stroke is not None:
            proposed[closed.id] = stroke
            painted = _over(revised, stroke)
            closed_ink_pixels = int(
                np.count_nonzero(((revised - painted).mean(2) > 35) & (fore < 0.5)) / scale**2
            )
    for row in group:
        if row.id in proposed:
            _write(root, row, proposed[row.id], box, scale)
    return {
        "same_visible_native_pixels": round(len(error_before) / scale**2),
        "mean_rgb_error_before": round(float(error_before.mean()), 3),
        "mean_rgb_error_after": round(float(error_after.mean()), 3),
        "closed_lash_ink_pixels": closed_ink_pixels,
        "brow_pixels": int((brow_paint[..., 3] > 45).sum() / scale**2),
        "upper_lash_pixels": int((upper_paint[..., 3] > 45).sum() / scale**2),
        "skin": np.uint8(np.clip(np.rint(revised), 0, 255)),
        "skin_mix": mix,
    }


def _paint_signature(root, rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(row.id.encode() if row.id else b"")
        digest.update(row.rect.model_dump_json().encode())
        with (root / row.image.path).open("rb") as data:
            digest.update(hashlib.file_digest(data, "sha256").digest())
    return digest.hexdigest()


def restore_eye_paint(
    manifest, plates, head_box, *, closed_expression=None, bare_face=None, foreground=None
):
    """Apply a completed eyeless substrate to a registered Layout, with its approved reference."""
    if not head_box:
        return {}
    if not plates or not (Path(plates) / "paint3.png").is_file():
        if bare_face and foreground and closed_expression:
            from .blink_paint import restore_missing_blinks

            return restore_missing_blinks(
                manifest, head_box, bare_face, foreground, closed_expression
            )
        return {}
    root = manifest.parent
    layout = LayoutManifest.model_validate_json(manifest.read_bytes())
    face = next((r for r in layout.layers if r.id == "face"), None)
    source = next((r for r in layout.layers if r.reference), None)
    whites = [r for r in layout.layers if {"eye", "white"} <= set(r.tags) and not r.variant]
    if not face or not source or len(whites) != 2:
        return {}
    painted_rows = [r for r in layout.layers if r.id == "face" or set(r.tags) & {"eye", "brow"}]
    signature = hashlib.sha256()
    inputs = [root / source.image.path, plates / "paint3.png", plates / "paint1.png"]
    if closed_expression:
        inputs.append(closed_expression)
    for path in inputs:
        with Path(path).open("rb") as data:
            signature.update(hashlib.file_digest(data, "sha256").digest())
    signature.update(json.dumps(head_box).encode())
    sources = signature.hexdigest()
    recorded = root / "eye-paint.json"
    if recorded.is_file():
        previous = json.loads(recorded.read_bytes())
        if previous.get("source_sha256") == sources and previous.get(
            "result_sha256"
        ) == _paint_signature(root, painted_rows):
            return previous.get("sides", {})
    face_rect = face.rect
    with Image.open(root / face.image.path) as fp:
        face_native = fp.convert("RGBA")
    hx, hy, span = head_box
    head = (hx, hy, span, span)
    proof = {}
    with (
        Image.open(root / source.image.path) as original,
        Image.open(plates / "paint3.png") as clean,
        Image.open(plates / "paint1.png") as wisps,
        Image.open(closed_expression) if closed_expression else nullcontext(None) as closed,
    ):
        for eye in whites:
            group = [row for row in layout.layers if row.group == eye.group]
            r = eye.rect
            w = r.width
            cx = r.left + w * 0.5
            box = (
                int(np.floor(cx - w * 0.90)),
                int(np.floor(r.top - w * 0.92)),
                int(np.ceil(cx + w * 0.90)),
                int(np.ceil(r.top + r.height + w * 0.31)),
            )
            scale = min(5, max(2, int(np.ceil(eye.image.width / w))))
            o = source.rect
            ref = np.asarray(_sample(original, (o.left, o.top, o.width, o.height), box, scale))
            skin = _plate(root, face, box, scale)
            donor = np.asarray(_sample(clean, head, box, scale))
            fg = np.asarray(_sample(wisps, head, box, scale))
            variant = np.asarray(_sample(closed, head, box, scale)) if closed else None
            msg = _repaint_side(root, layout, group, ref, skin, donor, fg, variant, box, scale)
            if not msg:
                continue
            # Save only the recovered orbital underpaint into the existing face sprite.
            rgb = Image.fromarray(msg.pop("skin"))
            a = Image.fromarray(np.uint8(255 * np.clip(msg.pop("skin_mix") * 6, 0, 1)))
            dx, dy = face_native.width / face_rect.width, face_native.height / face_rect.height
            loc = (round((box[0] - face_rect.left) * dx), round((box[1] - face_rect.top) * dy))
            dst = (round((box[2] - box[0]) * dx), round((box[3] - box[1]) * dy))
            patch = rgb.resize(dst, Image.Resampling.LANCZOS).convert("RGBA")
            face_native.paste(patch, loc, a.resize(dst, Image.Resampling.LANCZOS))
            proof[eye.id] = msg
    if proof:
        face_native.save(root / face.image.path)
        write_layout_manifest(layout, manifest)
        recorded.write_text(
            json.dumps(
                {
                    "sides": proof,
                    "source_sha256": sources,
                    "result_sha256": _paint_signature(root, painted_rows),
                },
                indent=2,
            )
        )
    return proof
