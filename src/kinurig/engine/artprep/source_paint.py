"""Transfer the approved illustration onto the exposed surface of registered native-resolution parts."""

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from .strand_contacts import separate_strands
from .turn_paint import reconcile_neck, register_hair_light


def pendant_footprint(alpha):
    """The cast shadow and the painted interior of an open hoop travel with the jewellery."""
    contours, _ = cv2.findContours(
        (alpha > 30).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    footprint = np.zeros_like(alpha)
    for curve in contours:
        _, _, w, h = cv2.boundingRect(curve)
        cv2.drawContours(footprint, [curve], -1, 255, cv2.FILLED)
        width = max(1, round(min(w, h) * 0.15))
        cv2.drawContours(footprint, [curve], -1, 255, width * 2)
    return footprint


def head_underpaint_mask(layers, out, canvas):
    w, h = canvas
    guard = np.zeros((h, w), np.uint8)
    for entry in layers:
        tags = set(entry.get("tags", ()))
        if not {"pendant", "headwear"} & tags:
            continue
        rect = entry["rect"]
        x, y, pw, ph = (round(rect[k]) for k in ("left", "top", "width", "height"))
        if x < 0 or y < 0 or x + pw > w or y + ph > h:
            continue
        with Image.open(out / entry["image"]["path"]) as im:
            alpha = np.asarray(im.getchannel("A").resize((pw, ph), Image.Resampling.LANCZOS))
        # A generated pendant can be off-register by a couple of pixels. Include its own
        # size-scaled margin beyond the crop, so its outer ink won't survive on the hair.
        pad = max(3, round(min(pw, ph) * 0.20))
        footprint = pendant_footprint(np.pad(alpha, pad))
        # Openwork crowns and crescent pins also cast a shadow in their
        # negative space. Never stamp that shadow back onto the clean fringe.
        if "headwear" in tags:
            points = cv2.findNonZero(footprint)
            if points is not None:
                cv2.fillConvexPoly(footprint, cv2.convexHull(points), 255)
        left, top, right, bottom = (
            max(0, x - pad),
            max(0, y - pad),
            min(w, x + pw + pad),
            min(h, y + ph + pad),
        )
        roi = guard[top:bottom, left:right]
        piece = footprint[top - y + pad : bottom - y + pad, left - x + pad : right - x + pad]
        np.maximum(roi, piece, out=roi)
    return guard


def verify_hair_under_earwear(layers, out, footprint, outer, front):
    """Compare the hidden hair to the independent segmentation, including the inside of hoops."""
    report = {}
    if not footprint.any():
        return report
    for entry in layers:
        key = entry.get("id", "")
        plate = (
            outer
            if key.startswith("outer_hair_")
            else front
            if key.startswith("temple_lock_")
            else None
        )
        if plate is None:
            continue
        r = entry["rect"]
        x, y, w, h = (round(r[name]) for name in ("left", "top", "width", "height"))
        box = np.s_[y : y + h, x : x + w]
        raw = plate[box]
        with Image.open(out / entry["image"]["path"]) as image:
            painted = np.asarray(image.convert("RGBA"))
        covered = (footprint[box] > 0) & (raw[..., 3] > 180) & (painted[..., 3] > 180)
        if not covered.any():
            continue
        delta = np.abs(painted[covered, :3].astype(np.int16) - raw[covered, :3])
        report[key] = {"pixels_checked": int(covered.sum()), "max_channel_error": int(delta.max())}
        if delta.max() > 2:
            raise ValueError(f"耳饰下的独立发束底画出现了残印：{key}")
    return report


def restore_source_surfaces(layers, out, source):
    h, w = source.shape[:2]
    owner = np.zeros((h, w), np.uint16)
    count = np.zeros((h, w), np.uint8)
    above = np.zeros_like(count)
    landmarks = np.zeros_like(count)
    moving_jewels = head_underpaint_mask(layers, out, (w, h))
    face_width = next(
        (r["rect"]["width"] for r in layers if r.get("tags") == ["face"]),
        min(w, h) * 0.12,
    )
    eye_y = []
    records = []
    for entry in layers:
        tags = set(entry.get("tags", ()))
        if (
            entry.get("reference")
            or entry.get("variant")
            or {"eye", "closed"} <= tags
            or {"mouth", "open"} <= tags
            or tags & {"teeth", "tongue"}
        ):
            continue
        rect = entry["rect"]
        x, y, pw, ph = (round(rect[k]) for k in ("left", "top", "width", "height"))
        if x < 0 or y < 0 or x + pw > w or y + ph > h:
            continue
        path = out / entry["image"]["path"]
        with Image.open(path) as im:
            native = im.size == (pw, ph)
            alpha = np.asarray(im.getchannel("A").resize((pw, ph), Image.Resampling.LANCZOS))
        box = np.s_[y : y + ph, x : x + pw]
        records.append((entry, native, path, x, y, pw, ph, alpha))
        count[box] += (alpha > 12).astype(np.uint8)
        owner[box][alpha > 64] = len(records)
        if tags & {"eye", "brow", "mouth"}:
            pad = max(3, round(pw * 0.08))
            landmarks[
                max(0, y - pad) : min(h, y + ph + pad), max(0, x - pad) : min(w, x + pw + pad)
            ] = 1
        if {"eye", "white"} <= tags:
            eye_y.append(y + ph / 2)
    reach = max(3, round(max(h, w) / 370))
    distance, nearest = distance_transform_edt(owner == 0, return_indices=True)
    closest = owner[tuple(nearest)]
    sa = source[..., 3]
    inside = cv2.distanceTransform((sa > 64).astype(np.uint8), cv2.DIST_L2, 5)
    outside = cv2.distanceTransform((sa <= 64).astype(np.uint8), cv2.DIST_L2, 5)
    edge = (inside <= reach) & (outside <= reach) & (count <= 1) & (distance <= reach)
    proof = {}
    for n in range(len(records), 0, -1):
        entry, native, path, x, y, pw, ph, alpha = records[n - 1]
        if native:
            l, t = max(0, x - reach), max(0, y - reach)
            r, b = min(w, x + pw + reach), min(h, y + ph + reach)
            box = np.s_[t:b, l:r]
            rect = np.s_[y - t : y - t + ph, x - l : x - l + pw]
            material = np.zeros((b - t, r - l, 4), np.uint8)
            with Image.open(path) as im:
                material[rect] = np.asarray(im.convert("RGBA"))
            ref = source[box]
            padded = max(3, reach // 2 * 2 + 1)
            guard = (
                cv2.dilate((above[box] > 20).astype(np.uint8), np.ones((padded, padded), np.uint8))
                > 0
            )
            # Exposed interiors can inherit the high-frequency original brushwork. A
            # landmark box stays blank on the face even when a generated brow has a hole.
            safe = (material[..., 3] > 245) & (ref[..., 3] > 245) & ~guard
            tags = set(entry.get("tags", ()))
            if tags & {"face", "hair", "neck"}:
                safe &= moving_jewels[box] == 0
            if "neck" in tags or entry["id"] == "upper_torso_skin":
                # The approved flat painting contains the chin's V-shaped cast shadow;
                # the specialist's independent throat plate supplies the uncovered skin.
                safe[:] = False
            if entry["id"] == "face":
                safe &= landmarks[box] == 0
            close_color = np.abs(material[..., :3].astype(np.int16) - ref[..., :3]).max(2) < 112
            if entry["id"] == "face" and eye_y:
                # Match the low-frequency skin tone even across moving eye and fringe
                # boundaries. Only independently visible, skin-coloured samples vote,
                # so no eyelid, eyebrow or fringe outline can be baked into the face.
                delta = ref[..., :3].astype(np.float32) - material[..., :3].astype(np.float32)
                anchors = safe & (np.abs(delta).max(2) < 45)
                sigma = max(3, 0.065 * pw)
                support = cv2.GaussianBlur(anchors.astype(np.float32), (0, 0), sigma)
                average = cv2.GaussianBlur(delta * anchors[..., None], (0, 0), sigma)
                np.divide(average, np.maximum(0.05, support[..., None]), out=average)
                tint = np.clip(average, -18, 18) * np.clip(support * 7, 0, 1)[..., None]
                skin_pixels = material[..., 3] > 0
                material[skin_pixels, :3] = np.rint(
                    np.clip(material[skin_pixels, :3].astype(float) + tint[skin_pixels], 0, 255)
                )
                # A frontal illustration bakes the bangs' hard cast shadow into the
                # exposed forehead. The bare-head plate already contains uninterrupted
                # skin needed on a turn. The rig supplies its own moving hair shadow.
                orbital = np.arange(t, b)[:, None] < np.median(eye_y) + 0.08 * ph
                safe &= ~orbital
            interior = safe & close_color
            contact = None
            if entry["id"] == "face":
                # An abrupt transition at the eye exclusion leaves a rectangular cheek
                # edge on animated bare skin. Keep the approved gradients at the cheek.
                dist = cv2.distanceTransform(interior.astype(np.uint8), cv2.DIST_L2, 5)
                blend = np.clip(dist / max(3, 0.055 * pw), 0, 1)
                if eye_y:
                    # The exposed cheek and jaw outline travels with the face. Preserve
                    # its real ink and antialiasing on the face all the way to the edge.
                    inset = cv2.distanceTransform(
                        (material[..., 3] > 80).astype(np.uint8), cv2.DIST_L2, 5
                    )
                    jaw = (np.arange(t, b)[:, None] > np.median(eye_y) + ph * 0.055) & (
                        inset < max(4, pw * 0.052)
                    )
                    blend[interior & jaw] = 1
                blend = blend[..., None]
                material[..., :3] = np.rint(material[..., :3] * (1 - blend) + ref[..., :3] * blend)
            elif {"hair", "back"} <= tags:
                plate = material.copy()
                material[interior, :3] = ref[interior, :3]
                contact = register_hair_light(
                    plate,
                    material,
                    np.uint8(guard) * 255,
                    max(3, round(0.08 * face_width)),
                    protected=moving_jewels[box] != 0,
                )
            else:
                material[interior, :3] = ref[interior, :3]
            # At an outer silhouette only the one registered owner receives the source
            # alpha. This never paints the character onto a hidden shoulder or hair plate.
            contour = edge[box] & (closest[box] == n) & ~guard
            if tags & {"face", "hair", "neck"}:
                contour &= moving_jewels[box] == 0
            material[contour] = ref[contour]
            material[material[..., 3] == 0] = 0
            painted = Image.fromarray(material)
            trimmed = painted.getbbox()
            if trimmed:
                painted = painted.crop(trimmed)
                painted.save(path)
                entry["rect"].update(
                    left=l + trimmed[0],
                    top=t + trimmed[1],
                    width=painted.width,
                    height=painted.height,
                )
                entry["image"].update(width=painted.width, height=painted.height)
                proof[entry["id"]] = {
                    "source_interior": int(interior.sum()),
                    "single_owner_contour": int(contour.sum()),
                }
                if contact:
                    proof[entry["id"]]["moving_contact"] = contact
        prev = above[y : y + ph, x : x + pw]
        np.maximum(prev, alpha, out=prev)
    front_first = list(reversed(layers))
    for key, record in reconcile_neck(front_first, out, (w, h), proof).items():
        proof[key]["neck_join"] = record
    for key, evidence in separate_strands(front_first, out, registered=proof).items():
        proof[key]["strand_edge"] = evidence
    return proof
