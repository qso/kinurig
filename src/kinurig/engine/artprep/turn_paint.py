"""Contacts exposed by a turn in an independently painted stack."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def _ease(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def _contact_steps(diff, solid, above):
    """Count discontinuities in the *added correction*, not painted strand edges."""
    count = large = 0
    for axis in (0, 1):
        a = solid.swapaxes(0, axis)
        edge = (a[1:] & a[:-1]).swapaxes(0, axis) & np.diff(above >= 80, axis=axis)
        count += int(edge.sum())
        large += int((np.abs(np.diff(diff, axis=axis)[edge]).max(axis=1) > 20).sum())
    return count, large


def register_hair_light(plate, restored, above, radius, *, protected=None):
    """Carry broad illumination through an overlap without copying the occluder's edge.

    A flattened reference contains boundaries of the ears, collar and other
    locks. A binary copy of its exposed pixels leaves islands of light and
    sometimes a second earring on the moving hair. Treat the neighbourhood
    of each moving contact separately from fully visible hair. Retain the
    independent strand texture and alpha. Never use a hidden reference pixel.
    """
    transfer = (above < 12) & (plate[..., 3] >= 245)
    if not transfer.any() or not (above >= 64).any():
        return {}
    distance = cv2.distanceTransform(np.uint8(above < 12), cv2.DIST_L2, 5)
    edge = max(2.0, radius * 0.32)
    contact = (distance <= edge) & (plate[..., 3] >= 200) & (restored[..., 3] >= 200)
    if protected is not None:
        transfer &= ~protected
        contact &= ~protected
    if not contact.any():
        return {}
    pigment = plate[..., :3]
    diff = restored[..., :3].astype(np.float32) - pigment
    # A multi-channel jump (a jewel or a piece of clothing) is not lighting.
    reliable = transfer & (np.ptp(diff, axis=2) < 42) & (np.abs(diff).max(axis=2) < 100)
    weight = reliable * _ease(distance / edge)
    sigma = max(1.4, min(radius * 1.15, min(plate.shape[:2]) / 6))

    def blur(values):
        return cv2.GaussianBlur(values, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)

    support = blur(weight)
    # Keep the light continuous across the contact. A hard cutoff on sample
    # confidence leaves a second halo just behind the original edge.
    smooth = blur(weight[..., None] * diff) / (support[..., None] + 0.02)
    hidden = cv2.distanceTransform(np.uint8(above >= 12), cv2.DIST_L2, 5)
    smooth *= _ease((3.5 * radius - hidden) / (3 * radius))[..., None]
    mix = _ease((distance - 1) / (edge - 1))
    # In the covered region extend only the low frequencies of the same
    # paint's visible side, fading out where no reliable sample is nearby.
    change = smooth * (1 - mix[..., None]) + diff * (transfer * mix)[..., None]
    proposed = np.clip(np.rint(pigment + change), 0, 255).astype(np.uint8)
    changed = contact & (proposed != restored[..., :3]).any(axis=2)
    if not changed.any():
        return {}
    solid = (restored[..., 3] > 223) & (plate[..., 3] > 223)
    edges, before = _contact_steps(diff, solid, above)
    diff[changed] = proposed[changed].astype(np.float32) - pigment[changed]
    _, after = _contact_steps(diff, solid, above)
    if after > before:
        return {}
    restored[changed, :3] = proposed[changed]
    return {
        "pixels": int(changed.sum()),
        "under_cover": int((changed & (above >= 245)).sum()),
        "radius": radius,
        "edge_pairs": edges,
        "jumps_before": before,
        "jumps_after": after,
    }


def restore_contacts(layers, folder, sources, radius, report):
    """Run after global registration so a fix cannot migrate to a neighbouring layer."""
    for layer in layers:
        key = layer["id"]
        if key not in sources:
            continue
        x, y, plate, cover = sources.pop(key)
        path = folder / layer["image"]["path"]
        with Image.open(path) as image:
            rendered = np.array(image.convert("RGBA"))
        # Finishing the silhouette may also have expanded its crop.
        l, t = (round(layer["rect"][tag]) for tag in ("left", "top"))
        h, w = cover.shape
        region = rendered[y - t : y - t + h, x - l : x - l + w]
        if region.shape != plate.shape:
            continue
        if record := register_hair_light(plate, region, cover, radius):
            Image.fromarray(rendered).save(path)
            report[key]["moving_contact"] = record


def _matching_neck(ink, neck, jaw):
    """Locate a second chin contour on a garment by shape AND underlying skin."""
    face_y, face_x = np.nonzero(jaw > 126)
    if not len(face_x):
        return None
    width = np.ptp(face_x)
    if width < 36:
        return None
    cut = int(face_y.max())
    radius = max(2, round(width * 0.022))
    # Work in columns under the chin. Beards, high collars and independent
    # neckline strokes should fail the geometric or colour evidence.
    cols = np.flatnonzero(neck[cut, :, 3] > 210)
    if len(cols) < width * 0.12 or len(cols) > width * 0.68:
        return None
    top = np.argmax(ink[:, cols, 3] > 60, axis=0)
    bottom = len(jaw) - 1 - np.argmax(jaw[::-1, cols] > 126, axis=0)
    sample = np.minimum(top + radius, len(jaw) - 1)
    support = neck[sample, cols]
    cloth = ink[sample, cols]
    delta = np.abs(cloth[:, :3].astype(float) - support[:, :3])
    match = (
        (abs(top - bottom) <= radius)
        & (bottom >= cut - 0.22 * width)
        & (support[:, 3] > 235)
        & (cloth[:, 3] > 160)
        & (delta.max(1) < 38)
    )
    if (
        match.mean() < 0.68
        or np.ptp(top[match]) < width * 0.045
        or np.max(top[match]) < cut - radius
    ):
        return None

    row = np.arange(len(ink))[:, None]
    offsets = row - top[None, :]
    original = ink[:, cols]
    backing = neck[:, cols]
    covered = (original[..., 3] > 0) & (backing[..., 3] > 235)
    # Remove the copied stroke by taking the colour of the skin immediately
    # underneath it. Do not alter the garment matte, its outline or the collar.
    distance = np.abs(original[..., :3].astype(float) - backing[..., :3]).max(2)
    confidence = 1 - _ease((distance - 38) / 40)
    blend = (1 - _ease((offsets - 0.5 * radius) / (2 * radius))) * confidence
    blend *= match & covered & (offsets >= -radius)
    return cols, blend


def reconcile_neck(layers, folder, size, registered):
    """Restrict the operation to independent plates being assembled, front to back."""
    from .strand_flow import _plate

    def active(r):
        return not r.get("variant") and r.get("visible", True) and r.get("opacity", 1) >= 0.99

    faces = [i for i, r in enumerate(layers) if r.get("tags") == ["face"] and active(r)]
    necks = [i for i, r in enumerate(layers) if r.get("tags") == ["neck"] and active(r)]
    if len(faces) != 1 or len(necks) != 1 or faces[0] >= necks[0]:
        return {}
    jaw = np.asarray(_plate(folder, layers[faces[0]], size))[..., 3]
    neck = np.asarray(_plate(folder, layers[necks[0]], size))
    report = {}
    for layer in layers[faces[0] + 1 : necks[0]]:
        key = layer.get("id")
        if key not in registered or set(layer["tags"]) != {"top"} or not active(layer):
            continue
        r = layer["rect"]
        if any(layer["image"][dim] != r[dim] for dim in ("width", "height")):
            continue
        if r["top"] >= layers[faces[0]]["rect"]["top"] + layers[faces[0]]["rect"]["height"]:
            continue
        piece = np.array(_plate(folder, layer, size))
        pair = _matching_neck(piece, neck, jaw)
        if pair is None:
            continue
        cols, blend = pair
        y, x = np.nonzero(blend > 0)
        if not len(y):
            continue
        w = blend[y, x, None]
        x = cols[x]
        old = piece[y, x, :3]
        new = np.rint(old * (1 - w) + neck[y, x, :3] * w).astype(np.uint8)
        piece[y, x, :3] = new
        l, t, w, h = (round(r[tag]) for tag in ("left", "top", "width", "height"))
        region = piece[t : t + h, l : l + w]
        if region.shape[:2] != (h, w):
            continue
        Image.fromarray(region).save(folder / layer["image"]["path"])
        report[key] = {
            "support": layers[necks[0]]["id"],
            "columns": len(set(x)),
            "pixels": int(np.any(new != old, axis=1).sum()),
        }
    return report


def soften_internal_joins(layers, folder, report, sources):
    """Remove a dark fringe only on a supported, hidden mantle-to-mantle seam.

    Broad hair painted on two touching plates often has a dark line along
    the cut behind the jaw. When the head turns, a row of antialiased dots
    emerges on the underlying plate. Do not soften exterior contours, tips,
    visible curls or layers separated by a large colour change.
    """
    from .strand_flow import _plate

    face = next((r for r in layers if r.get("tags") == ["face"] and not r.get("variant")), None)
    if not face or len(sources) < 2:
        return
    rect = face["rect"]
    width = rect["width"]
    if width < 36:
        return
    # A local canvas bounds temporary storage even on a full-size illustration.
    left = max(0, round(rect["left"] - width))
    top = max(0, round(rect["top"]))
    size = round(3 * width), round(rect["height"] + width * 0.62)
    backing = np.zeros((*size[::-1], 4), np.uint8)
    radius = max(2, width * 0.028)
    for row in reversed(layers):
        key = row.get("id")
        if key not in sources or report[key].get("planning", {}).get("role") != "mantle":
            continue
        r = row["rect"]
        x, y, _, cover = sources[key]
        l, t = int(r["left"]), int(r["top"])
        placed = {**row, "rect": {**r, "left": l - left, "top": t - top}}
        patch = np.array(_plate(folder, placed, size))
        if backing[..., 3].any():
            within = np.zeros(size[::-1], dtype=np.uint8)
            area = Image.fromarray(within)
            area.paste(Image.fromarray(cover), (x - left, y - top))
            held = np.asarray(area) >= 245
            depth = cv2.distanceTransform(np.uint8(backing[..., 3] > 220), cv2.DIST_L2, 5)
            inset = cv2.distanceTransform(np.uint8(patch[..., 3] > 48), cv2.DIST_L2, 5)
            use = held & (depth > radius) & (inset < radius) & (patch[..., 3] > 24)
            iy, ix = np.nonzero(use)
            front = patch[iy, ix, :3].astype(float)
            below = backing[iy, ix, :3].astype(float)
            difference = below - front
            # Low-opacity inky fragments with a like-hued, lighter plate below.
            strength = _ease((difference.mean(axis=1) - 3) / 16)
            strength *= 1 - _ease((np.ptp(difference, axis=1) - 19) / 19)
            strength *= 1 - _ease((inset[iy, ix] - 1) / (radius - 1))
            strength *= _ease((depth[iy, ix] - radius) / radius)
            change = np.rint(0.86 * difference * strength[:, None])
            if np.any(change):
                path = folder / row["image"]["path"]
                with Image.open(path) as im:
                    native = np.array(im.convert("RGBA"))
                if native.shape[:2] == (r["height"], r["width"]):
                    patch[iy, ix, :3] = np.clip(front + change, 0, 255).astype(np.uint8)
                    native[iy + top - t, ix + left - l] = patch[iy, ix]
                    Image.fromarray(native).save(path)
                    report[key]["internal_join_pixels"] = int((change != 0).any(axis=1).sum())
        backing = np.asarray(
            Image.alpha_composite(Image.fromarray(backing), Image.fromarray(patch))
        )
