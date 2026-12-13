"""Prepare registered facial artwork in crop-space pixels."""

import cv2
import numpy as np
from PIL import Image


def facial_texture_on_canvas(image, bounds, crop):
    """Store a dense crop on integer canvas edges shared by PSD, QA and the live rig."""
    l, t, r, b = bounds
    x, y, extent = crop
    scale = extent / image.width
    left, top = int(np.floor(l * scale + x)), int(np.floor(t * scale + y))
    width = int(np.ceil(r * scale + x)) - left
    height = int(np.ceil(b * scale + y)) - top
    dense_size = max(1, round(width / scale)), max(1, round(height / scale))
    sample_box = (
        (left - x) / scale,
        (top - y) / scale,
        (left + width - x) / scale,
        (top + height - y) / scale,
    )
    part = image.transform(dense_size, Image.Transform.EXTENT, sample_box, Image.Resampling.BICUBIC)
    return part, (left, top, width, height)


def source_lip_paint(face, original, guide, crop, foreground):
    """Separate the original closed stroke, lip shading and highlight from local skin."""
    y, x = np.where(guide[..., 3] > 24)
    scale = crop[2] / guide.shape[0]
    cx, cy = (
        (x.min() + x.max() + 1) / 2 * scale + crop[0],
        ((y.min() + y.max() + 1) / 2 * scale + crop[1]),
    )
    width = max(7, (np.ptp(x) + 1) * scale)
    h, w = original.shape[:2]
    l, t = max(0, int(cx - width * 0.85)), max(0, int(cy - width * 0.55))
    box = np.s_[t : min(h, int(cy + width * 0.75) + 1), l : min(w, int(cx + width * 0.85) + 1)]
    art, skin = original[box], face[box]
    yy, xx = np.indices(art.shape[:2])
    radius = np.hypot(
        (xx + l + 0.5 - cx) / (width * 0.66), (yy + t + 0.5 - cy - width * 0.10) / (width * 0.36)
    )
    valid = (art[..., 3] > 245) & (skin[..., 3] > 245) & (foreground[box] < 16)
    boundary = valid & (radius >= 1) & (radius < 1.4)
    if boundary.sum() < 8:
        return None
    # Estimate the neighbouring skin gradient separately on each plate. This does not
    # require matching the generator's bare-face colour to the original portrait.
    coordinates = np.stack([np.ones_like(xx), xx - xx.mean(), yy - yy.mean()], axis=-1)

    def skin_gradient(image):
        colours = image[..., :3].astype(float)
        fit, *_ = np.linalg.lstsq(coordinates[boundary], colours[boundary], rcond=None)
        return coordinates @ fit

    baseline = skin_gradient(art)
    target = art[..., :3].astype(float)
    contrast = np.max(np.abs(target - baseline), axis=2)
    # A generator can leave a faint line on its nominally blank face. Clean it before
    # fitting the movable lip's alpha over this actual backing.
    blank = skin_gradient(skin)
    ghost = valid & (radius < 1) & (contrast > 9) & (abs(skin[..., :3] - blank).max(axis=2) > 11)
    skin[ghost, :3] = np.clip(np.rint(blank[ghost]), 0, 255)
    back = skin[..., :3].astype(float)
    delta = target - back
    needed = np.where(
        delta < 0, -delta / np.maximum(back, 1), delta / np.maximum(255 - back, 1)
    ).max(axis=2)
    coverage = np.clip(np.maximum((contrast - 2) / 25, needed), 0, 1)
    coverage *= valid & (radius < 1) & (contrast > 3)
    alpha = np.ceil(coverage * 255).astype(np.uint8)
    if not np.any(alpha > 100):
        return None
    result = np.zeros_like(original)
    active = alpha > 0
    colour = back[active] + delta[active] * (255.0 / alpha[active, None])
    result[box][active, :3] = np.clip(np.rint(colour), 0, 255).astype(np.uint8)
    result[box][..., 3] = alpha
    return result


def dense_closed_lip(source, ink, crop):
    """Register a fine micro stroke over the original lip's soft colour wash.

    A thick painted lip, a differently shaped smile or an unregistered
    line retains its source paint. Keep the same canvas rectangle.
    """
    if source is None or ink.shape[0] / crop[2] < 1.6:
        return None
    y, x = np.where(source[..., 3] > 25)
    iy, ix = np.where(ink[..., 3] > 60)
    if min(len(x), len(ix)) < 8 or np.ptp(x) < 6:
        return None
    density = ink.shape[0] / crop[2]
    width = float(np.ptp(x) + 1)
    if (
        0.8 > (np.ptp(ix) + 1) / density / width
        or (np.ptp(ix) + 1) / density / width > 1.2
        or np.ptp(iy) > np.ptp(ix) * 0.27
        or len(ix) > np.ptp(ix) ** 2 * 0.12
    ):
        return None
    gap = [
        (ix.min() + ix.max()) / 2 - ((x.min() + x.max() + 1) / 2 - crop[0]) * density,
        np.median(iy) - (np.median(y) - crop[1]) * density,
    ]
    if np.linalg.norm(gap) > width * density * 0.11:
        return None
    l, t, r, b = Image.fromarray(source).getbbox()
    size = ink.shape[:2]
    paint = Image.fromarray(source[t:b, l:r]).resize(
        (round((r - l) * density), round((b - t) * density)), Image.Resampling.LANCZOS
    )
    x0, y0 = round((l - crop[0]) * density), round((t - crop[1]) * density)
    if x0 < 0 or y0 < 0 or x0 + paint.width > size[1] or y0 + paint.height > size[0]:
        return None
    stroke = ink[y0 : y0 + paint.height, x0 : x0 + paint.width].copy()
    if np.count_nonzero(stroke[..., 3] > 60) < 0.97 * len(ix):
        return None
    # Retain the low contrast and corner colours of the approved drawing.
    stroke[..., 3] = np.rint(stroke[..., 3] * 0.57).astype(np.uint8)
    paint.alpha_composite(Image.fromarray(stroke))
    total = np.zeros_like(ink)
    total[y0 : y0 + paint.height, x0 : x0 + paint.width] = np.asarray(paint)
    return total


def register_open_eye(reference, skin, foreground, layers, *, density=1.0):
    """Register an open eye locally, preserving each moving layer's hidden underpaint."""
    ownership = np.maximum.reduce([part[..., 3] for part in layers.values()])
    ys, xs = np.where(ownership > 12)
    padding = max(5, round(np.ptp(xs) * 0.13))
    t, l = max(0, ys.min() - padding), max(0, xs.min() - padding)
    box = np.s_[t : ys.max() + padding + 1, l : xs.max() + padding + 1]
    target = reference[box][..., :3].astype(np.float32)
    under = skin[box][..., :3].astype(np.float32)
    foreground = foreground[box]
    plates = {k: part[box] for k, part in layers.items()}
    neutral = under.copy()
    for part in plates.values():
        a = part[..., 3:4].astype(np.float32) / 255
        neutral = neutral * (1 - a) + part[..., :3] * a
    # Repaint differences cannot justify a global face warp. A bounded displacement
    # field uses each eye's visible edges, with hair-occluded regions excluded.
    usable = (foreground < 128) & (reference[box][..., 3] > 128)
    guide = np.where(usable[..., None], target, neutral).astype(np.uint8)

    def gray(rgb):
        return cv2.cvtColor(np.uint8(np.clip(rgb, 0, 255)), cv2.COLOR_RGB2GRAY)

    flow = cv2.calcOpticalFlowFarneback(gray(guide), gray(neutral), None, 0.5, 3, 15, 4, 5, 1.2, 0)
    limit = max(2.0, np.ptp(xs) * 0.045)
    magnitude = np.linalg.norm(flow, axis=2, keepdims=True)
    flow *= np.minimum(1, limit / np.maximum(magnitude, 0.001))
    yy, xx = np.indices(guide.shape[:2], dtype=np.float32)
    mx, my = xx + flow[..., 0], yy + flow[..., 1]
    for key, image in plates.items():
        premul = image.astype(np.float32)
        premul[..., :3] *= premul[..., 3:4] / 255
        aligned = cv2.remap(premul, mx, my, cv2.INTER_LINEAR)
        np.divide(
            aligned[..., :3] * 255,
            aligned[..., 3:4],
            out=aligned[..., :3],
            where=aligned[..., 3:4] > 0,
        )
        plates[key] = np.uint8(np.clip(np.rint(aligned), 0, 255))
    # Retain the original colour only on its own visible material. In particular
    # a highlight, pupil, or eyelash cannot be transferred onto the eye white.
    occupied = cv2.dilate(np.uint8(foreground > 64), np.ones((3, 3), np.uint8)).astype(bool)
    exposed = {}
    for key, plate in reversed(plates.items()):
        exposed[key] = ~occupied
        occ = cv2.dilate(np.uint8(plate[..., 3] > 28), np.ones((3, 3), np.uint8))
        occupied |= occ.astype(bool)
    back = under
    result = {}
    for key, plate in plates.items():
        a = plate[..., 3:4].astype(np.float32) / 255
        visible = exposed[key] & usable & (a[..., 0] > 0.15)
        if key == "white":
            visible &= np.linalg.norm(_lab(plate) - _lab(guide), axis=2) < 12
        elif key == "iris":
            depth = cv2.distanceTransform(np.uint8(plate[..., 3] > 64), cv2.DIST_L2, 5)
            rim_match = np.linalg.norm(_lab(plate) - _lab(guide), axis=2) < 19
            visible &= (depth > 2.5) | rim_match
        else:
            # Preserve the source stroke on its own mesh where its hue agrees with ink.
            visible &= np.linalg.norm(_lab(plate) - _lab(guide), axis=2) < 45
        desired = (target - back * (1 - a)) / np.maximum(0.01, a)
        if density > 1.4 and key in {"iris", "eyelash", "eyelash_lower"}:
            # The guide may be a 20-pixel eye resized to 150 pixels. Use
            # it for registration and palette, not to replace pupil detail,
            # catchlights and fine ink. A robust shift preserves local contrast.
            solid = visible & (a[..., 0] > 0.88)
            if np.count_nonzero(solid) >= 12:
                paint = plate[..., :3][solid].astype(np.float32)
                residual = target[solid] - paint
                median = np.median(residual, axis=0)
                shift = np.clip(median, -16, 16) * 0.62
                # A different ink colour may be consistent across the entire lash.
                # Correct a coherent tint only. Local eyelash edges and iris sparkle
                # must never be inferred from the small full-character reference.
                if key.startswith("eyelash") and np.max(np.abs(median)) > 24:
                    candidate = np.clip(median, -64, 64) * 0.92
                    before = np.max(abs(residual - shift), axis=1)
                    after = np.max(abs(target[solid] - (paint + candidate).clip(0, 255)), axis=1)
                    if np.mean(after < before) >= 0.75 and np.median(after) < 0.65 * np.median(
                        before
                    ):
                        shift = candidate
                painted = plate[..., 3] > 0
                plate[painted, :3] = np.clip(np.rint(plate[painted, :3] + shift), 0, 255)
        else:
            plate[..., :3][visible] = np.clip(np.rint(desired[visible]), 0, 255)
        if key == "iris" and density > 1.4:
            # Treat subpixel opacity noise inside the iris as solid.
            # Otherwise the isolated catchlight uncovers a pinhole.
            interior = cv2.erode(np.uint8(plate[..., 3] > 230), np.ones((3, 3), np.uint8))
            plate[interior > 0, 3] = 255
        back = back * (1 - a) + plate[..., :3] * a
        corrected = np.zeros_like(layers[key])
        corrected[box] = plate
        result[key] = corrected
    return result


def restore_nose_paint(face, original, eye_boxes, lips, crop, foreground):
    """Register original nose shading to the bare face, between the eye line and upper lip."""
    scale = crop[2] / lips.shape[0]
    eyes = [np.array([(l + r) / 2, (t + b) / 2]) for l, t, r, b in eye_boxes]
    center = (eyes[0] + eyes[1]) / 2
    mouth_y, mouth_x = np.where(lips[..., 3] > 64)
    if not mouth_x.size:
        return
    span = abs(eyes[0][0] - eyes[1][0]) * scale
    x = (0.5 * center[0] + 0.5 * np.median(mouth_x)) * scale + crop[0]
    y = (0.40 * center[1] + 0.60 * np.median(mouth_y)) * scale + crop[1]
    yy, xx = np.ogrid[: face.shape[0], : face.shape[1]]
    radius = np.hypot((xx - x) / max(2, span * 0.165), (yy - y) / max(3, span * 0.205))
    weight = np.clip((1 - radius) * 4, 0, 1)
    clear = (face[..., 3] > 240) & (original[..., 3] > 240) & (foreground < 8)
    region = radius < 1
    if region.any() and clear[region].mean() > 0.98:
        active = region & clear
        w = weight[active, None]
        face[active, :3] = np.rint(original[active, :3] * w + face[active, :3] * (1 - w))


def complete_sclera(white, iris, reference):
    """Restore the backing when the service paints two crescents around a transparent iris hole."""
    from scipy.ndimage import distance_transform_edt

    a, pupil = white[..., 3], iris[..., 3]
    ys, xs = np.nonzero(a > 80)
    _, ix = np.nonzero(pupil > 100)
    if not len(xs) or not len(ix):
        return white
    cx = float(np.median(ix))
    h = ys.max() - ys.min() + 1
    if not xs.min() < cx < xs.max() or h < 4:
        return white
    yy, xx = np.ogrid[: a.shape[0], : a.shape[1]]
    inner = (pupil > 128) & (np.abs(xx - cx) < max(2, np.ptp(ix) * 0.2))
    inner &= (yy >= ys.min() + h * 0.15) & (yy <= ys.max() - h * 0.12)
    if not inner.any() or np.mean(a[inner] > 80) > 0.56:
        return white
    # A fully painted iris may include a hidden cap. Only include pigment beyond the top
    # or bottom of the exposed white if the original painting shows it inside the aperture.
    gap = np.abs(iris[..., :3].astype(np.int16) - reference[..., :3].astype(np.int16)).max(2)
    window = (
        (xx >= xs.min())
        & (xx <= xs.max())
        & (yy >= ys.min() - h * 0.20)
        & (yy <= ys.max() + h * 0.08)
    )
    visible = (gap < 62) | ((yy >= ys.min() + 0.12 * h) & (yy <= ys.max() - 0.12 * h))
    ownership = np.maximum(a, np.where(window & visible, pupil, 0))
    for y in range(
        max(0, round(ys.min() - h * 0.20)), min(a.shape[0], round(ys.max() + h * 0.08) + 1)
    ):
        columns = np.flatnonzero(ownership[y] > 108)
        if columns.size >= 2:
            ownership[y, columns[0] : columns[-1] + 1] = 255
    added = ownership > a
    closest = distance_transform_edt(a < 145, return_distances=False, return_indices=True)
    result = white.copy()
    # Nearest painted white carries the original upper-lid shading underneath a moving iris.
    result[added, :3] = white[tuple(closest[:, added])][:, :3]
    result[..., 3] = ownership
    return result


def source_brow(guide, reference, bare, hair):
    """A line-only micro pass can trace the outside of an originally solid eyebrow."""
    mask = guide[..., 3] > 32
    rows, cols = np.nonzero(mask)
    if len(cols) < 6:
        return guide
    margin = max(4, round((np.ptp(rows) + 1) * 0.48))
    x, y = max(0, cols.min() - margin), max(0, rows.min() - margin)
    box = np.s_[y : rows.max() + margin + 1, x : cols.max() + margin + 1]
    local = mask[box].astype(np.uint8)
    points = cv2.findNonZero(local)
    hull = np.zeros_like(local)
    cv2.fillConvexPoly(hull, cv2.convexHull(points), 1)
    near = cv2.dilate(hull, np.ones((max(3, margin // 2), max(3, margin // 2)), np.uint8)) > 0
    art = reference[box][..., :3].astype(float)
    skin = bare[box][..., :3].astype(float)
    free = (hair[box] < 48) & (reference[box][..., 3] > 220) & (bare[box][..., 3] > 200)
    ring = ~near & free & (np.abs(art - skin).max(2) < 55)
    if ring.sum() < 8:
        return guide
    yy, xx = np.indices(local.shape)
    coords = np.stack([np.ones_like(xx), xx - xx.mean(), yy - yy.mean()], axis=-1)
    fit = np.linalg.lstsq(coords[ring], art[ring], rcond=None)[0]
    difference = np.abs(art - coords @ fit).max(2)
    hot = (difference > max(13, np.median(difference[ring]) * 2.8)) & near & free
    _, ids, stats, _ = cv2.connectedComponentsWithStats(hot.astype(np.uint8))
    if len(stats) < 2:
        return guide
    best = 1 + np.bincount(ids[local > 0], minlength=len(stats))[1:].argmax()
    core = ids == best
    if (core & (local > 0)).sum() < max(4, local.sum() * 0.12):
        return guide
    region = cv2.dilate(core.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & free
    alpha = np.clip(difference / max(23, np.percentile(difference[core], 70) * 0.65), 0, 1) * region
    needed = np.where(
        art < skin, (skin - art) / np.maximum(1, skin), (art - skin) / np.maximum(1, 255 - skin)
    ).max(2)
    alpha = np.maximum(alpha, needed * region)
    ink = np.zeros_like(guide)
    rgb = skin + (art - skin) / np.maximum(alpha[..., None], 1 / 255)
    ink[box][..., :3] = np.rint(np.clip(rgb, 0, 255))
    ink[box][..., 3] = np.rint(255 * alpha)
    ink[ink[..., 3] <= 3] = 0
    return ink


def clean_iris_remove_lashes(iris_rgba, eyelash_rgba, eyewhite_rgba, lash_dilate_px=3):
    """Recover one pigmented iris, retaining its brushwork and completing the hidden upper rim."""
    from scipy.ndimage import binary_fill_holes, distance_transform_edt

    y, x = np.where(eyewhite_rgba[..., 3] > 40)
    if x.size < 12 or np.ptp(x) < 5:
        raise ValueError("Sclera too small to fit")
    margin = max(4, int(np.ptp(x) // 3))
    box = np.s_[
        max(0, y.min() - margin) : y.max() + margin + 1,
        max(0, x.min() - margin) : x.max() + margin + 1,
    ]
    iris, white = iris_rgba[box], eyewhite_rgba[box]
    kernel = np.ones((lash_dilate_px, lash_dilate_px), np.uint8)
    lash = cv2.dilate((eyelash_rgba[box][..., 3] > 40).astype("uint8"), kernel)
    visible = (iris[..., 3] > 40) & (white[..., 3] > 80) & (lash == 0)
    # An iris pass may include the entire white of the eye. The independently drawn
    # sclera supplies a local background colour, also for grey and low-saturation eyes.
    rgb = iris[..., :3]
    darker = white[..., :3].mean(axis=2) - rgb.mean(axis=2)
    saturation = np.ptp(rgb, axis=2).astype(float)
    pigment = visible & ((darker > 26) | (saturation > np.ptp(white[..., :3], axis=2) + 24.0))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(pigment.astype("uint8"))
    if n < 2:
        raise ValueError("Iris missing after separating the sclera and eyelashes")
    idx = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    paint = binary_fill_holes(labels == idx)
    left, top, width, height = stats[idx, :4]
    if width < 4 or height < 4:
        raise ValueError("Iris pigment is too small to complete")
    # Fill highlights that touch the exposed top edge as well as enclosed ones.
    for row in range(top, top + height):
        columns = np.flatnonzero(paint[row])
        if columns.size:
            paint[row, columns[0] : columns[-1] + 1] = True
    yy, xx = np.indices(paint.shape)
    rx = width * 0.5
    ry = max(rx, height * 0.52)
    widest = np.flatnonzero(paint.sum(axis=1) >= width * 0.90)
    cx = (
        np.median([np.flatnonzero(paint[row])[[0, -1]].mean() for row in widest])
        if widest.size
        else left + (width - 1) / 2
    )
    cy = top + height - 0.5 - ry
    radius = np.hypot((xx - cx) / rx, (yy - cy) / ry)
    # The hidden cap uses the shaded upper pigment. Mirroring the lower half would
    # duplicate the pupil, the reflection and the bright lower crescent.
    cap = (yy < cy) & (radius < 1) & ~paint
    dark = np.percentile(iris[paint, :3], 23, axis=0)
    nearest = distance_transform_edt(~paint, return_distances=False, return_indices=True)
    patch = np.zeros_like(iris)
    patch[paint] = iris[paint]
    patch[cap, :3] = np.minimum(iris[tuple(nearest[:, cap])][:, :3], dark)
    patch[cap, 3] = np.rint(255 * np.clip((1 - radius[cap]) * rx, 0, 1))
    out = np.zeros_like(iris_rgba)
    out[box] = patch
    return out


def separate_catchlight(iris):
    """Lift enclosed specular paint while leaving iris colour beneath the moving highlight."""
    from scipy.ndimage import binary_fill_holes

    y, x = np.where(iris[..., 3] > 32)
    box = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
    part = iris[box]
    opaque = part[..., 3] > 175
    rgb = part[..., :3]
    light = (rgb.min(axis=2) > 215) & (np.ptp(rgb, axis=2) < 38) & opaque
    count, labels, stats, centers = cv2.connectedComponentsWithStats(light.astype("uint8"))
    area = opaque.sum()
    chosen = [
        i
        for i in range(1, count)
        if max(3, area * 0.004) <= stats[i, cv2.CC_STAT_AREA] <= area * 0.15
        and centers[i, 1] < 0.62 * part.shape[0]
    ]
    if not chosen:
        # A warm reflection may miss a white-only threshold. Favor the
        # brightest compact island high in the iris over the lower glow.
        warm = (rgb.min(axis=2) > 190) & (np.ptp(rgb, axis=2) < 55) & opaque
        count, labels, stats, centers = cv2.connectedComponentsWithStats(warm.astype("uint8"))
        chosen = [
            i
            for i in range(1, count)
            if max(4, area * 0.005) <= stats[i, cv2.CC_STAT_AREA] <= area * 0.08
            and centers[i, 1] < 0.54 * part.shape[0]
            and np.mean(rgb[labels == i]) > 209
        ]
        if not chosen:
            return iris, None
        chosen = [max(chosen, key=lambda i: np.mean(rgb[labels == i]))]
    mask = cv2.dilate(np.isin(labels, chosen).astype("uint8"), np.ones((3, 3), np.uint8))
    mask = binary_fill_holes(mask) & opaque
    base = iris.copy()
    base[box][..., :3] = cv2.inpaint(rgb.copy(), mask.astype("uint8"), 2.5, cv2.INPAINT_TELEA)
    # An antialiased edge already carries the source coverage on the lifted layer.
    # Retain the underpaint under fully opaque highlights and avoid doubling alpha at the rim.
    # Tiny alpha roundoff (253..254) inside an otherwise solid iris
    # must not punch a hole when the highlight moves off its base.
    base[box][..., 3][mask & (part[..., 3] < 253)] = 0
    highlight = np.zeros_like(iris)
    highlight[box][mask] = part[mask]
    return base, highlight


def relaxed_closed_lid(closed, white):
    """Register the painted closed stroke to the lower rim for an ordinary blink."""
    rows, cols = np.where(white[..., 3] > 96)
    width = np.ptp(cols) + 1
    pad = max(5, round(width / 3))
    box = np.s_[
        max(0, rows.min() - pad) : rows.max() + pad + 1,
        max(0, cols.min() - pad) : cols.max() + pad + 1,
    ]
    ink, aperture = closed[box], white[box][..., 3] > 96
    n, labels, stats, _ = cv2.connectedComponentsWithStats((ink[..., 3] > 40).astype("uint8"))
    if n < 2:
        raise ValueError("闭眼差分中缺少睫毛")
    stroke = labels == (1 + stats[1:, cv2.CC_STAT_AREA].argmax())
    source_x = np.flatnonzero(stroke.any(axis=0))
    target_x = np.flatnonzero(aperture.any(axis=0))
    # Corners keep their original elevation. The centre of the lash comes to
    # rest just above the lower rim, instead of rising into a smiling arch.
    rim = []
    for x in target_x:
        top, bottom = np.flatnonzero(aperture[:, x])[[0, -1]]
        rim.append(bottom - 0.17 * (bottom - top))
    yy, xx = np.indices(aperture.shape, dtype=np.float32)
    # A soft blink still has a shallow arc. Following every pixel of a pointed
    # eye corner here would produce hooks at the ends of the closed stroke.
    u = np.linspace(0, 1, len(target_x))
    middle = (u > 0.20) & (u < 0.80)
    slope, level = (
        np.polyfit(u[middle], np.asarray(rim)[middle], 1)
        if middle.sum() > 1
        else (0.0, np.median(rim))
    )
    eye_height = np.ptp(rows) + 1
    curve = level + slope * u - eye_height * 0.17 * (2 * u - 1) ** 2
    baseline = np.interp(xx[0], target_x, curve)
    line = np.interp(xx[0], source_x, [np.median(np.where(stroke[:, x])[0]) for x in source_x])
    rgba = np.where(stroke[..., None], ink, 0).astype(np.float32)
    rgba[..., :3] *= rgba[..., 3:4] / 255
    result = np.zeros_like(closed)
    mapped = cv2.remap(
        rgba, xx, (line + (yy - baseline) / 0.82).astype(np.float32), cv2.INTER_LINEAR
    )
    np.divide(
        mapped[..., :3] * 255, mapped[..., 3:4], out=mapped[..., :3], where=mapped[..., 3:4] > 0
    )
    result[box] = np.clip(np.rint(mapped), 0, 255).astype(np.uint8)
    return result


def _lab(image):
    return cv2.cvtColor(
        np.ascontiguousarray(image[..., :3], dtype=np.float32) / 255, cv2.COLOR_RGB2Lab
    )


def extract_closed_lid(variant, bare_face, foreground, white):
    """Find a connected closed stroke differing from the local skin, inside the eye aperture."""
    y, x = np.where(white[..., 3] > 96)
    if not x.size:
        raise ValueError("缺少眼白，无法定位闭眼睫毛")
    w, h = int(np.ptp(x)) + 1, int(np.ptp(y)) + 1
    px, py = max(3, round(w * 0.24)), max(2, round(h * 0.28))
    box = np.s_[max(0, y.min() - py) : y.max() + 1 + py, max(0, x.min() - px) : x.max() + 1 + px]
    edited, skin, hair = variant[box], bare_face[box], foreground[box]
    aperture = white[box][..., 3] > 96
    safe = (edited[..., 3] > 96) & (skin[..., 3] > 96) & (hair < 160)
    if not np.any(safe & aperture):
        raise ValueError("发层遮住整个眼白，请检查头发与五官的配准")
    lab = _lab(edited)
    skin_lab = _lab(skin)
    offset = np.median((lab - skin_lab)[safe & aperture], axis=0)
    background = skin_lab + offset
    difference = lab - background
    contrast = np.linalg.norm(difference, axis=2)
    # The registered blank face supplies the local skin gradient. Using a perceptual
    # distance keeps light lashes on dark skin and bright red lashes on fair skin.
    threshold = max(7.0, np.percentile(contrast[safe & aperture], 30) * 2.2)
    xx = np.indices(aperture.shape)[1]
    aperture_x = np.flatnonzero(aperture.any(axis=0))
    center = (xx >= aperture_x[0] + w * 0.17) & (xx <= aperture_x[-1] - w * 0.17)
    sample = safe & aperture & center
    if not sample.any():
        raise ValueError("闭眼差分缺少可辨识的中央睫毛")
    deep = sample & (contrast >= max(threshold, np.percentile(contrast[sample], 80)))
    if not deep.any():
        raise ValueError("闭眼差分与皮肤缺少可辨识的色差")
    color = np.median(lab[deep], axis=0)
    stroke_color = color - background
    strength = np.sum(difference * stroke_color, axis=2) / np.maximum(
        1, np.sum(stroke_color * stroke_color, axis=2)
    )
    off_color = np.linalg.norm(difference - strength[..., None] * stroke_color, axis=2)
    pigment = np.uint8(
        safe
        & (contrast > threshold)
        & (strength > 0.29)
        & (off_color < np.maximum(7, 0.58 * contrast))
    )
    n, labels, stats, _ = cv2.connectedComponentsWithStats(pigment)
    scores = []
    for i in range(1, n):
        _, _, width, height, area = stats[i]
        overlap = np.count_nonzero((labels == i) & aperture)
        if width >= max(3, w * 0.28) and width >= height and overlap >= max(2, w * 0.08):
            scores.append((overlap * width / max(area, 1) ** 0.5, i))
    if not scores:
        raise ValueError("闭眼差分没有可与眼白配准的睫毛，请检查闭眼素材")
    stroke = labels == max(scores)[1]
    # At an outer corner a strand can touch the stroke. Fit its curvature through the
    # middle of the aperture and reject pixels well outside the brush's vertical extent.
    cols = np.flatnonzero((stroke & center).any(axis=0))
    if len(cols) >= 6:
        rows = [np.flatnonzero(stroke[:, col]) for col in cols]
        local_x = (cols - aperture_x.mean()) / w
        poly = np.polyfit(local_x, [np.median(a) for a in rows], 2)
        curve = np.polyval(poly, np.clip((xx - aperture_x.mean()) / w, -0.55, 0.55))
        half_height = max(2, np.percentile([np.ptp(a) + 1 for a in rows], 75) * 0.68)
        yy = np.indices(stroke.shape)[0]
        stroke &= np.abs(yy - curve) <= half_height
    result = np.zeros_like(variant)
    result[box][stroke] = edited[stroke]
    return relaxed_closed_lid(result, white)


def align_and_detint_variant(
    orig_rgba,
    variant_rgba,
    edit_mask,
    max_shift_px=3.0,
    tint_band_px=10,
    max_tint_delta=24,
    feather_px=4,
):
    def gradient(image):
        # Composite transparent RGB on white before estimating texture displacement.
        alpha = image[..., 3:4].astype("float32") / 255
        gray = cv2.cvtColor(image[..., :3] * alpha + 255 * (1 - alpha), cv2.COLOR_RGB2GRAY)
        return cv2.magnitude(cv2.Sobel(gray, -1, 1, 0), cv2.Sobel(gray, -1, 0, 1))

    edit = np.uint8(edit_mask != 0)
    outside = cv2.distanceTransform(1 - edit, cv2.DIST_L2, 5)
    # Avoid shifted eye/mouth edges and the Sobel stencil on both sides of their mask.
    align_weights = np.clip((outside - max_shift_px - 2) / 4, 0, 1)
    (dx, dy), quality = cv2.phaseCorrelate(
        gradient(orig_rgba) * align_weights, gradient(variant_rgba) * align_weights
    )
    if not np.isfinite([dx, dy, quality]).all() or quality < 0.1 or np.hypot(dx, dy) > max_shift_px:
        raise ValueError(f"Expression alignment needs review ({dx:.1f}, {dy:.1f} px)")
    h, w = edit_mask.shape
    aligned = cv2.warpAffine(variant_rgba, np.float32([[1, 0, -dx], [0, 1, -dy]]), (w, h))
    inside = cv2.distanceTransform(edit, cv2.DIST_L2, 5)
    ring = (
        (outside > 0)
        & (outside <= tint_band_px)
        & (orig_rgba[..., 3] > 220)
        & (aligned[..., 3] > 220)
    )
    rgb = aligned[..., :3].astype("float32")
    if ring.any():
        tint = np.median(rgb[ring] - orig_rgba[ring, :3], axis=0)
        if abs(tint).max() <= max_tint_delta:
            rgb -= tint
    blend = (np.minimum(1, inside / max(feather_px, 0.01)) * (aligned[..., 3] > 0))[..., None]
    out = orig_rgba.copy()
    out[..., :3] = np.clip(orig_rgba[..., :3] * (1 - blend) + rgb * blend, 0, 255)
    return out


def open_mouth_roi(lip, eyes, size):
    lx, ly, rx, by = lip
    centers = [(l + r) * 0.5 for l, _, r, _ in eyes]
    # A drawn dot can turn into a much wider Ah. The eye span gives an independent scale.
    span = max(5, rx - lx, round(abs(centers[0] - centers[1]) * 0.35))
    cx = (lx + rx) / 2
    return (
        max(0, int(cx - span)),
        max(0, int(ly - span * 0.65)),
        min(size, int(cx + span + 1)),
        min(size, int(by + span * 1.25 + 1)),
    )


def _recover_aperture(roi, lab, aperture, valid, bounds):
    """A pale tooth can be connected to the face in a difference mask.

    Only close this kind of cut when a distinct, neutral enamel highlight
    sits just above the continuous dark cavity. A true open smile without
    teeth or a fully enclosed tooth is left untouched.
    """
    from scipy.ndimage import gaussian_filter1d

    left, top, w, h = bounds
    if min(w, h) < 20:
        return None
    yy, xx = np.indices(aperture.shape)
    u = (xx - left + 0.5) / w
    v = (yy - top + 0.5) / h
    inside = (u > 0.14) & (u < 0.86)
    first = np.argmax(aperture, axis=0)
    roof = top + int(0.30 * h)
    cuts = inside & (yy < roof) & (yy >= first) & ~aperture & aperture[roof]
    if np.count_nonzero(cuts.sum(0) >= 0.025 * h) < 0.10 * w:
        return None
    # Detect enamel directly in the expression, including pixels that
    # the earlier difference pass could not distinguish from skin.
    light = (lab[..., 0] > 87) & (np.linalg.norm(lab[..., 1:], axis=2) < 7.5)
    light &= valid & inside & (v < 0.32) & (v >= -0.06) & aperture[roof]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(light))
    if n < 2:
        return None
    k = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    x, y, width, depth, _ = stats[k]
    if not (0.12 * w <= width < 0.69 * w and 0.015 * h < depth < 0.24 * h):
        return None
    if abs(x + width / 2 - left - w / 2) > 0.16 * w:
        return None
    # Require a strip of dark pigment below, not a face highlight.
    below = lab[y + depth : y + depth + max(2, int(0.10 * h)), x : x + width, 0]
    if not below.size or np.median(below) > 76:
        return None
    # Trace a continuous top rim just outside the tooth, then follow the
    # actual corners. The lower contour can be cut by a skin highlight too.
    enamel = labels == k
    last = len(aperture) - 1 - np.argmax(aperture[::-1], axis=0)
    distance = abs(u[0] - 0.5)

    # Use both flanks, never a rectangular morphological closing. The
    # repair meets the artist's contour gradually with a smooth tangent.
    def bridge(edge, a, b, floor, ceiling):
        known = (distance >= a) & (distance < b) & (last > first)
        if known.sum() < 6:
            return edge
        coeff = np.polynomial.polynomial.polyfit(u[0, known] - 0.5, edge[known], 2)
        estimate = np.polynomial.polynomial.polyval(u[0] - 0.5, coeff)
        mix = np.clip((b - distance) / (b - a), 0.0, 1.0)
        mix = mix * mix * (3.0 - 2.0 * mix)
        line = edge * (1 - mix) + np.clip(estimate, floor, ceiling) * mix
        return gaussian_filter1d(line, max(1.0, w * 0.012))

    top_y = bridge(first, 0.27, 0.35, top, top + 0.12 * h)
    top_y = np.where(enamel.any(0), np.minimum(top_y, enamel.argmax(0) - 0.024 * h), top_y)
    bottom_y = bridge(last, 0.09, 0.23, top + 0.80 * h, top + h - 1)
    changed = (yy >= top_y) & (yy <= bottom_y)
    result = np.where(inside, changed, aperture) & valid & (last >= first)
    added = result & ~aperture
    if added.sum() > 0.16 * aperture.sum() or (aperture & ~result).sum() > 0.09 * aperture.sum():
        return None
    # Local pigment extends to the lower rim even where a small cut ran
    # through the painting. Retain the actual enamel colours on the roof.
    pigment = roi.copy()
    low = added & (v > 0.6)
    sy = np.maximum(0, last - max(2, int(0.04 * h)))
    pigment[low] = roi[sy[xx[low]], xx[low]]
    return pigment, result, enamel


def extract_open_mouth_parts(orig_head_rgba, mouth_open_variant_rgba, mouth_roi, lip_box=None):
    from scipy.ndimage import binary_fill_holes

    x, y, r, b = mouth_roi
    roi = mouth_open_variant_rgba[y:b, x:r]
    orig = orig_head_rgba[y:b, x:r]
    valid = (roi[..., 3] > 0) & (orig[..., 3] > 0)
    delta = np.abs(roi[..., :3].astype("int16") - orig[..., :3]).max(axis=2)
    changed = np.uint8((delta > 26) & valid)
    changed = cv2.morphologyEx(
        changed, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    n, labels, stats, centers = cv2.connectedComponentsWithStats(changed * valid)
    if n < 2:
        raise ValueError("Missing open-mouth difference")
    candidates = range(1, n)
    if lip_box:
        cx = (lip_box[0] + lip_box[2]) / 2 - x
        cy = (lip_box[1] + lip_box[3]) / 2 - y
        candidates = [
            i
            for i in candidates
            if abs(centers[i, 0] - cx) < (r - x) * 0.28 and abs(centers[i, 1] - cy) < (b - y) * 0.4
        ]
    if not candidates:
        raise ValueError("张嘴差分与原图嘴线错位，请复核张嘴素材")
    idx = max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    left, top, w, h = stats[idx, :4]
    if h < max(2, w * 0.06):
        raise ValueError("Mouth opening too narrow")
    aperture = binary_fill_holes(labels == idx) & valid
    lab = _lab(roi)
    repaired = _recover_aperture(roi, lab, aperture, valid, (left, top, w, h))
    if repaired is not None:
        roi, aperture, enamel = repaired
        lab = _lab(roi)
    yy, xx = np.indices(aperture.shape)
    u, v = (xx - left + 0.5) / w, (yy - top + 0.5) / h
    center = aperture & (u > 0.28) & (u < 0.72)
    cavity_seed = center & (v >= 0.24) & (v < 0.42)
    tongue_seed = center & (v > 0.56) & (v < 0.78)
    children = {}

    def lift(name, candidate, seed):
        count, islands, _, _ = cv2.connectedComponentsWithStats(np.uint8(candidate & aperture))
        if count < 2:
            return
        overlap = np.bincount(islands[seed], minlength=count)
        i = 1 + overlap[1:].argmax()
        if overlap[i] >= max(2, seed.sum() * 0.12):
            children[name] = islands == i

    if cavity_seed.any():
        cavity = np.median(lab[cavity_seed], axis=0)
        distance = np.linalg.norm(lab - cavity, axis=2)
        teeth = (
            (v < 0.46)
            & (lab[..., 0] > max(77, cavity[0] + 10))
            & (np.linalg.norm(lab[..., 1:], axis=2) < 21)
        )
        if repaired is not None:
            teeth = enamel
        lift("upper_teeth", teeth, center & (v < 0.32) & teeth)
        if tongue_seed.any():
            tongue = np.median(lab[tongue_seed], axis=0)
            separation = np.linalg.norm(tongue - cavity)
            if separation >= 8:
                tongue_dist = np.linalg.norm(lab - tongue, axis=2)
                tissue = (
                    (v >= 0.2)
                    & ~teeth
                    & (tongue_dist < distance * 1.1)
                    & (tongue_dist <= max(10, separation * 0.88))
                )
                lift("tongue", tissue, tongue_seed)

    base = np.zeros_like(orig_head_rgba)
    base[y:b, x:r][aperture] = roi[aperture]
    parts = {"mouth_open": base}
    if not children:
        return parts
    # Include the painted border of each feature up to the outer lip line. Thresholding
    # the white centres alone leaves an outlined set of teeth in the underlying cavity.
    radius = max(1, round(h * 0.06))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    interior = cv2.distanceTransform(np.uint8(aperture), cv2.DIST_L2, 5) > max(1, h * 0.024)
    owned = np.logical_or.reduce(list(children.values()))
    for name, child in children.items():
        extra = cv2.dilate(np.uint8(child), kernel).astype(bool) & interior & ~owned
        children[name] = child | extra
        owned |= extra
    moved = owned
    # Repaint exposed tissue from actual cavity pixels. Copying the visible tongue or teeth
    # into the cavity creates a second stationary shape as soon as its deformer moves.
    candidates = aperture & ~moved
    inner = candidates & (distance < max(5, np.percentile(distance[cavity_seed], 65)))
    if not inner.any():
        return parts
    # Normalized convolution propagates local cavity shading smoothly into the
    # covered area. Nearest-colour inpainting leaves radiating seams in large tongues.
    weights = np.float32(inner)
    sigma = max(2, h * 0.21)
    smooth = cv2.GaussianBlur(weights[..., None] * roi[..., :3], (0, 0), sigma)
    coverage = cv2.GaussianBlur(weights, (0, 0), sigma)[..., None]
    fill = np.broadcast_to(np.median(roi[inner, :3], axis=0), smooth.shape).copy()
    np.divide(smooth, coverage, out=fill, where=coverage > 0.001)
    base[y:b, x:r][moved, :3] = np.clip(np.rint(fill[moved]), 0, 255).astype(np.uint8)
    # The expression inherits the head matte. Even solid skin often has alpha 254
    # after resampling. Keep the backing beneath moving teeth and tongue, while
    # avoiding a second layer of antialiasing at a genuinely translucent contour.
    alpha = roi[..., 3]
    base[y:b, x:r][moved & (alpha < 250) & ~interior, 3] = 0
    for name, pixels in children.items():
        part = np.zeros_like(base)
        part[y:b, x:r][pixels] = roi[pixels]
        parts[name] = part
    return parts
