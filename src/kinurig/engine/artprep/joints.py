"""Occluded surfaces exposed by full-body articulation."""

import cv2
import numpy as np
from PIL import Image


def complete_neck(neck, face, artist=None):
    """Extend a generated V-cut receiver underneath the rotating jaw."""
    solid = neck[..., 3] > 120
    ys, xs = np.nonzero(solid)
    if not xs.size:
        return neck
    t, b, cx = ys.min(), ys.max() + 1, round(np.median(xs))
    first = np.flatnonzero(solid[:, cx])
    if not first.size:
        return neck
    chin = int(first[0])
    if chin >= b - 3:
        return neck
    row = np.flatnonzero(solid[chin + 2])
    if not len(row):
        return neck
    l, r = row[0], row[-1] + 1
    span = r - l
    if span < 12 or chin - t < span * 0.13:
        return neck
    top = max(0, round(t - 0.59 * span))
    bottom = min(b, round(chin + span * 0.44))
    x0, x1 = max(0, l - round(span * 0.12)), min(face.shape[1], r + round(span * 0.12))
    reg = np.s_[top:bottom, x0:x1]
    yy, xx = np.indices((bottom - top, x1 - x0))
    xx += x0
    yy += top
    mid = (l + r - 1) * 0.5
    reach = np.sqrt(np.maximum(0, 1 - ((xx - mid) / (0.51 * span)) ** 2))
    hidden = (
        (xx >= l)
        & (xx < r)
        & (yy >= chin - span * (0.51 + 0.28 * reach))
        & (face[reg][..., 3] > 220)
    )
    material = neck[reg].copy()
    if artist is not None:
        if artist.shape != neck.shape:
            raise ValueError("补画颈部须与已确认的角色画布对齐")
        backing = artist[reg]
        # A disconnected or shifted generated patch cannot replace the receiver.
        support = (
            solid[reg] & (yy >= chin) & (yy < chin + span * 0.24) & (abs(xx - mid) < span * 0.31)
        )
        if support.sum() and (backing[..., 3][support] > 128).mean() < 0.90:
            raise ValueError("补画的颈部未与原颈根对齐")
    else:
        # Reuse a genuinely painted throat row below the old painted jawline. Preserve
        # its own left/right hue gradient while extending the anatomical cylinder.
        sample = min(b - 1, round(chin + span * 0.34))
        indices = np.clip(xx, l + 1, r - 2)
        backing = neck[sample, indices].copy()
        backing[..., 3] = 255
    opaque = backing[..., 3].astype(float) / 255
    blend = np.clip((bottom - yy) / max(3, span * 0.30), 0, 1) * opaque
    existing = material[..., 3] > 0
    allowed = hidden | existing
    weight = (blend * allowed)[..., None]
    material[..., :3] = np.rint(material[..., :3] * (1 - weight) + backing[..., :3] * weight)
    material[..., 3] = np.maximum(material[..., 3], np.rint(255 * blend * hidden)).astype(np.uint8)
    material[material[..., 3] == 0] = 0
    result = neck.copy()
    result[reg] = material
    return result


def shoulder_socket(arm, shirt, centre):
    """Complete the skin or fabric behind an upper-arm root using its own proximal paint."""
    box = Image.fromarray(arm).getbbox()
    x0, y0, x1, y1 = box
    mirrored = (x0 + x1) * 0.5 > centre
    # Work in a common direction with the torso toward the right.
    a = arm[:, ::-1] if mirrored else arm
    trunk = shirt[:, ::-1] if mirrored else shirt
    h, w = a.shape[:2]
    length = y1 - y0
    rows = np.arange(y0 + max(2, round(length * 0.045)), min(y1, y0 + round(length * 0.16) + 1))
    if rows.size < 4:
        return None
    widths = (a[rows, :, 3] > 110).sum(axis=1)
    width = float(np.median(widths[widths > 0])) if (widths > 0).any() else 0
    if width < 8 or length < width * 2.1:
        return None
    bottom = min(h, round(y0 + min(width * 1.83, length * 0.27)))
    upper = a[y0:bottom, :, 3] > 100
    cols = np.flatnonzero(upper.any(axis=0))
    if cols.size < 3:
        return None
    l = max(0, int(cols[0] - width * 0.14))
    r = min(w, int(cols[-1] + width * 0.85))
    t = max(0, int(y0 - width * 0.09))
    src = a[t:bottom, l:r]
    shirt_part = trunk[t:bottom, l:r]
    alpha = src[..., 3]
    nrows, ncols = alpha.shape
    yy, xx = np.indices(alpha.shape)
    inside = cv2.distanceTransform((alpha > 135).astype(np.uint8), cv2.DIST_L2, 5)
    good = (inside > width * 0.11) & (yy > y0 - t + width * 0.19) & (yy < y0 - t + width * 1.4)
    if good.sum() < 25:
        return None
    rgb = src[..., :3].astype(float)
    median = np.median(rgb[good], axis=0)
    good &= np.abs(rgb - median).max(2) < 48
    if good.sum() < 20:
        return None
    coords = np.stack([np.ones_like(xx), xx / width, yy / width], axis=-1)
    fit = np.linalg.lstsq(coords[good], rgb[good], rcond=None)[0]
    paint = np.clip(coords @ fit, median - 30, median + 30)
    # The sleeve/skin narrows toward the armpit on the fixed body side. Its exterior
    # matches the shoulder silhouette; the inner finish has no painted costume outline.
    valid = np.flatnonzero((alpha > 96).any(axis=1))
    right = ncols - 1 - (alpha[valid, ::-1] > 96).argmax(axis=1)
    edge = np.interp(np.arange(nrows), valid, right)[:, None]
    depth = np.clip((yy - (y0 - t)) / max(1, bottom - y0 - 1), 0, 1)
    between = width * (0.82 * np.cos(depth * np.pi / 2) ** 1.3 + 0.04)
    fixed = np.clip((xx - edge + between) / max(1, width * 0.045), 0, 1) * np.clip(
        (1 - depth) * 13, 0, 1
    )
    fixed *= np.clip((alpha.astype(float) - 200) / 55, 0, 1)
    # A narrow, genuinely hidden bridge joins the shoulder to the side of the bodice.
    # This also closes a one-pixel matte seam between independently generated surfaces.
    close = cv2.morphologyEx(
        np.maximum(alpha, shirt_part[..., 3]), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )
    joint = np.zeros_like(arm)
    joint_view = joint[:, ::-1] if mirrored else joint
    patch = joint_view[t:bottom, l:r]
    patch[..., :3] = np.rint(np.clip(paint, 0, 255))
    patch[..., 3] = np.minimum(close, np.rint(255 * fixed)).astype(np.uint8)
    patch[patch[..., 3] == 0] = 0
    # Keep the shoulder cap attached at large raises. It may grow only into the opaque
    # bodice, which is drawn above this arm in the neutral pose.
    ycap = y0 - t + width * 0.49
    sample = round(ycap)
    socket_xs = np.flatnonzero(alpha[min(nrows - 1, sample)] > 96)
    if socket_xs.size:
        cx = np.quantile(socket_xs, 0.66)
        sphere = ((xx - cx) / (width * 0.58)) ** 2 + ((yy - ycap) / (width * 0.50)) ** 2
        cap = (sphere < 1) & (shirt_part[..., 3] > 245) & (alpha < 255)
        src[cap, :3] = np.rint(np.clip(paint[cap], 0, 255))
        src[cap, 3] = np.maximum(
            src[cap, 3], np.rint(255 * np.clip((1 - sphere[cap]) * width * 0.27, 0, 1))
        ).astype(np.uint8)
        # The stationary copper piping belongs to the bodice. Remove its duplicate from
        # the arm's formerly flat inner cut to avoid a straight dark line across lifted skin.
        near_shirt = cv2.dilate(
            (shirt_part[..., 3] > 120).astype(np.uint8),
            np.ones((max(3, round(width * 0.13) | 1),) * 2, np.uint8),
        ).astype(bool)
        rim = (xx >= edge - width * 0.09) & (alpha > 32) & near_shirt & (depth < 0.94)
        contrast = np.abs(src[..., :3].astype(float) - paint).max(2)
        fade = (rim * np.clip((contrast - 12) / 16, 0, 1))[..., None]
        src[..., :3] = np.rint(src[..., :3] * (1 - fade) + paint * fade)
    return joint


def clean_cast_shadows(layers, out, limb_folder, canvas):
    """Keep the graphic hem shadow off the receiver when a skirt can swing away."""
    from .anatomy import read_pass

    w, h = canvas
    # Painter order matters. A train behind the legs cannot cast an inked hem
    # onto their front, while a moving tassel or front panel can, even on a
    # layout with no explicitly tagged skirt. Work in canvas space throughout.
    receivers = [i for i, row in enumerate(layers) if row.get("id") in ("leg_l", "leg_r")]
    if not receivers:
        return {}
    casters = np.zeros((h, w), np.uint8)
    for entry in layers[max(receivers) + 1 :]:
        tags = set(entry.get("tags", []))
        if entry.get("reference") or entry.get("variant") or "rigid" in tags:
            continue
        if not (tags & {"skirt", "bottom", "ribbon"} or {"top", "accessory"} <= tags):
            continue
        rect = entry["rect"]
        x, y = round(rect["left"]), round(rect["top"])
        with Image.open(out / entry["image"]["path"]) as im:
            pw, ph = round(rect.get("width", im.width)), round(rect.get("height", im.height))
            x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + pw, w), min(y + ph, h)
            if x1 <= x0 or y1 <= y0:
                continue
            alpha = np.asarray(im.getchannel("A").resize((pw, ph), Image.Resampling.BILINEAR))
        region = casters[y0:y1, x0:x1]
        np.maximum(region, alpha[y0 - y : y1 - y, x0 - x : x1 - x], out=region)
    if not casters.any():
        return {}
    # Light from above casts the hem chiefly below the skirt, attenuating with distance.
    dist = cv2.distanceTransform((casters < 96).astype(np.uint8), cv2.DIST_L2, 5)
    result = {}
    legs = [read_pass(limb_folder, i, canvas) for i in (1, 2)]
    legs.sort(key=lambda m: float(np.median(np.where(m[..., 3] > 128)[1])), reverse=True)
    for entry in layers:
        if entry.get("id") not in ("leg_l", "leg_r"):
            continue
        i = 0 if entry["id"] == "leg_l" else 1
        r = entry["rect"]
        x, y = round(r["left"]), round(r["top"])
        path = out / entry["image"]["path"]
        with Image.open(path) as im:
            upper = np.array(im.convert("RGBA"))
        ph, pw = upper.shape[:2]
        if (
            x < 0
            or y < 0
            or x + pw > w
            or y + ph > h
            or (pw, ph) != (round(r.get("width", pw)), round(r.get("height", ph)))
        ):
            continue
        reg = np.s_[y : y + ph, x : x + pw]
        bare = legs[i][reg]
        rgb = upper[..., :3].astype(float)
        difference = bare[..., :3].astype(float) - rgb
        shade = difference @ [0.2126, 0.7152, 0.0722]
        # Use the independently drawn bare limb as colour evidence. Ordinary skin
        # highlights, boot ink, and true clothing pixels stay on their original meshes.
        supported = (
            (bare[..., 3] > 190) & (upper[..., 3] > 150) & (dist[reg] < min(h * 0.045, pw * 0.42))
        )
        strong = supported & (shade > 10) & (difference.min(2) > -14)
        raw = cv2.morphologyEx(strong.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(raw)
        ids = [j for j in range(1, count) if stats[j, 4] > max(28, pw * ph * 0.0004)]
        if not ids:
            continue
        area = cv2.dilate(np.isin(labels, ids).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(
            bool
        )
        fade = (supported & area) * np.clip((shade - 3) / 7, 0, 1)
        upper[..., :3] = np.rint(rgb + difference * fade[..., None])
        Image.fromarray(upper).save(path)
        result[entry["id"]] = int((fade > 0.5).sum())
    return result
