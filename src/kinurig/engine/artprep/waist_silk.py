"""Obtain separate material references for a waist silk crossing a shoulder silk."""

import hashlib
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .anatomy import read_pass
from .pass_cache import locked_artwork


async def prepare_waist_guides(provider, source, work):
    with Image.open(source) as image:
        image = image.convert("RGBA")
        ground = Image.new("RGB", image.size, "white")
        ground.paste(image, mask=image.getchannel("A"))
    digest = hashlib.sha256(ground.tobytes()).hexdigest()
    dest = work / "waist_guides"
    # A normal rerun is free. A changed garment painting creates its own paid
    # checkpoint, leaving every previously approved layout reproducible.
    async with locked_artwork(dest):
        if dest.exists():
            input_image = dest / "source.png"
            if input_image.is_file() and all((dest / f"layer{i}.png").is_file() for i in (1, 2)):
                with Image.open(input_image) as prior:
                    if (
                        prior.size == ground.size
                        and hashlib.sha256(prior.convert("RGB").tobytes()).hexdigest() == digest
                    ):
                        return dest
            dest = work / f"waist_guides-{digest[:16]}"
            if all((dest / f"layer{i}.png").is_file() for i in (1, 2)):
                return dest
        with tempfile.TemporaryDirectory(dir=work) as stage:
            art = Path(stage) / "art"
            art.mkdir()
            ground.save(art / "source.png")
            instructions = [
                "empty white; isolate independently drawn floor-length hip or waist fabric. Exclude the separate arm-hung or shoulder-hung silk and its ornaments. All coordinates, contours, trim, material colours and folds must stay registered with the input",
                "only the long waist or hip-attached textile on the VIEWER LEFT including its lower curls, folded faces, gold/printed edges and the continuing waist fabric underneath the crossing of the shorter shoulder-hung cloth. Complete the material through the crossing. No free shoulder scarf, hand-suspended ornaments, residual flecks or opposite side; return transparent if absent",
                "only the corresponding long layered waist or hip textile on the VIEWER RIGHT through all the way to its tip. Reconstruct the hidden waist fabric through the separate shoulder scarf. Include the continuing natural contour and its own trim only. No arm-attached shoulder scarf, detached ornaments or flecks; return transparent if absent",
            ]
            artifacts = await provider.decompose_layers(
                art / "source.png", instructions, art, "layer", optional_indices={1, 2}
            )
            (art / "usage.json").write_text(
                json.dumps([a.cost.model_dump() for a in artifacts if a.cost])
            )
            art.rename(dest)
    return dest


def _calibrated(raw, old, trusted, sigma):
    # The specialist's clean plate reconstructs texture, but its dye density and
    # opacity can differ from the approved art. Calibrate on neighbouring exposed fabric.
    weight = trusted.astype(np.float32)
    norm = cv2.GaussianBlur(weight, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    difference = old.astype(np.float32) - raw
    values = difference[trusted]
    if not len(values):
        return raw.copy()
    global_offset = np.median(values, axis=0)
    offset = cv2.GaussianBlur(
        difference * weight[..., None], (0, 0), sigma, borderType=cv2.BORDER_REPLICATE
    )
    shift = (offset + 0.04 * global_offset) / (0.04 + norm[..., None])
    result = np.clip(raw + shift, 0, 255)
    # An inferred opacity offset can never paint beyond a semantic silhouette.
    result[..., 3] *= np.clip(raw[..., 3] / 24, 0, 1)
    return result


def _solve_layers(under, over, target, clean_under_alpha, clean_over_alpha):
    # The lower silk has a complete independent painting. Lock its pigment, so a gold
    # upper hem or its diagonal silhouette cannot remain printed when the upper moves.
    # The original composite provides a target only where the two real materials meet.
    bottom = np.rint(under).clip(0, 255).astype(np.uint8)
    top = np.rint(over).clip(0, 255).astype(np.uint8)
    a = bottom[..., 3].astype(np.float32) / 255
    prior = top[..., 3].astype(np.float32) / 255
    T = target[..., 3].astype(np.float32) / 255
    # The alpha observation is poorly conditioned when the lower silk is near opaque.
    # Preserve the upper plate's independent coverage in that limit.
    smoothness = 0.035
    v = np.clip(((T - a) * (1 - a) + smoothness * prior) / ((1 - a) ** 2 + smoothness), 0, 1)
    v = np.clip(v, prior * 0.55, np.minimum(1, prior * 1.6 + 0.025))
    top[..., 3] = np.rint(255 * v).astype(np.uint8)
    pix = target[..., :3] * T[..., None] + 127.5 * (1 - T[..., None])
    base = bottom[..., :3] * a[..., None] + 127.5 * (1 - a[..., None])
    solved = (pix - (1 - v[..., None]) * base) / np.maximum(v[..., None], 0.004)
    # The upper ribbon must retain its own line and folds. Only allow a local colour
    # calibration supported by its independent plate, not a second copy of lower trim.
    top[..., :3] = np.rint(
        np.clip(solved, np.maximum(over[..., :3] - 35, 0), np.minimum(over[..., :3] + 35, 255))
    ).astype(np.uint8)
    only_upper = (clean_under_alpha == 0) & (clean_over_alpha > 0)
    only_lower = (clean_over_alpha < 2) & (clean_under_alpha > 0)
    bottom[only_lower] = target[only_lower]
    bottom[only_upper] = 0
    top[only_upper] = target[only_upper]
    top[only_lower] = 0
    bottom[bottom[..., 3] == 0] = 0
    top[top[..., 3] == 0] = 0
    return bottom, top


def correct_crossing(donor, carrier, size, guide_s, guide_w, approved, other, waist_over=True):
    """Only use two independently drawn silhouettes if the broad rooted band registers.

    Correct its intersections with a second, already identified shoulder attachment;
    never transfer colour from skin, hair, skirt or any unrelated overlapping material.
    """
    row, waist, x, y = donor
    target, sleeve, u, v = carrier
    l, t = max(x, u), max(y, v)
    r, b = (
        min(x + waist.shape[1], u + sleeve.shape[1]),
        min(y + waist.shape[0], v + sleeve.shape[0]),
    )
    if r <= l or b <= t:
        return None
    wref = read_pass(guide_w, 1 if "right" in row.tags else 2, size, semantic_tag="sheer_fabric")
    sref = read_pass(guide_s, 3 if "right" in target.tags else 4, size, semantic_tag="sheer_fabric")
    ref = wref[y : y + waist.shape[0], x : x + waist.shape[1], 3] > 20
    outside = sref[y : y + waist.shape[0], x : x + waist.shape[1], 3] < 5
    main = waist[..., 3] > 20
    agree = np.count_nonzero(outside & ref & main) / max(
        1, np.count_nonzero(outside & (ref | main))
    )
    area = main.sum() / max(1, np.count_nonzero(ref))
    out = {
        "waist": row.id,
        "carrier": target.id,
        "guide_footprint_iou_outside_sleeve": round(agree, 5),
        "area_ratio": round(float(area), 5),
    }
    if agree < 0.84:
        return {
            **out,
            "status": "review",
            "reason": "the independently painted waistband is unregistered or has a different silhouette",
        }
    cr = np.s_[t:b, l:r]
    wc = np.s_[t - y : b - y, l - x : r - x]
    sc = np.s_[t - v : b - v, l - u : r - u]
    clean_s = sref[cr]
    clean_w = wref[cr]
    lower = sleeve[sc].copy()
    upper = waist[wc].copy()
    raw_s = clean_s[..., 3]
    raw_w = clean_w[..., 3]
    old_w = upper[..., 3]
    if not (raw_s > 14).any():
        return out
    touch = (raw_s > 3) & ((old_w > 2) | (raw_w > 3))
    if not touch.any():
        return out
    margin = max(3, round(min(size) * 0.003))
    near = (
        cv2.dilate(touch.astype(np.uint8), np.ones((margin * 2 + 1, margin * 2 + 1), np.uint8)) > 0
    )
    region = near & (raw_s > 2)
    # A contact at the shoulder root can be perfectly good existing tailoring. Only
    # rebuild a continuous crossing with a substantial internal hole jointly proven
    # by both guides and torn lower coverage. Detached flecks were handled individually.
    holes = (
        (raw_w > 100)
        & (raw_s > 80)
        & (old_w < 20)
        & (np.abs(lower[..., 3].astype(np.int16) - raw_s) > 38)
    )
    _, components, stats, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8), 8)
    hole_pixels = np.bincount(components.ravel(), weights=holes.ravel(), minlength=len(stats))
    damaged = hole_pixels >= np.maximum(24, 0.003 * stats[:, cv2.CC_STAT_AREA])
    damaged[0] = False
    region &= damaged[components]
    if not region.any():
        return {
            **out,
            "status": "pass",
            "independent_underpaint_pixels": 0,
            "unexplained_visible_pixels": 0,
        }
    # For a crossing hidden by a third material there is no source colour evidence.
    # Its existing composited material pair is the local optical target instead.
    low_paint, upper_paint = Image.fromarray(lower), Image.fromarray(upper)
    old_pair = np.asarray(
        Image.alpha_composite(low_paint, upper_paint)
        if waist_over
        else Image.alpha_composite(upper_paint, low_paint)
    )
    visible = other[cr] == 0
    target_color = np.where(visible[..., None], np.asarray(approved)[cr], old_pair)
    agree_s = (lower[..., 3] > 30) & (raw_s > 30) & (old_w < 3) & (raw_w < 3) & visible
    agree_w = (upper[..., 3] > 30) & (raw_w > 30) & (raw_s < 3) & visible
    sigma = max(5, min(size) * 0.012)
    low = _calibrated(clean_s, lower, agree_s, sigma)
    high = _calibrated(clean_w, upper, agree_w, sigma)
    clear = (raw_w < 2) & (raw_s > 3)
    # If a waistband is present in both guides but their outside contours differ by
    # a pixel, the registered old edge can define its contribution to the overlap.
    # Never extend a band into the independently empty area of its clean companion.
    high[clear] = 0
    if waist_over:
        new_s, new_w = _solve_layers(low, high, target_color, raw_s, raw_w)
    else:
        new_w, new_s = _solve_layers(high, low, target_color, raw_w, raw_s)
    reject = region & (target_color[..., 3] > 10) & (new_s[..., 3] == 0) & (new_w[..., 3] == 0)
    region &= ~reject
    sleeve[sc][region] = new_s[region]
    waist[wc][region] = new_w[region]
    yy, xx = np.nonzero(region)
    return {
        **out,
        "status": "pass",
        "source_bounds": [
            int(l + xx.min()),
            int(t + yy.min()),
            int(l + xx.max() + 1),
            int(t + yy.max() + 1),
        ],
        "independent_underpaint_pixels": int(region.sum()),
        "unexplained_visible_pixels": int(reject.sum()),
        "connected_sleeve_residue_removed_pixels": int(
            np.count_nonzero(region & clear & (old_w > 0))
        ),
        "waist_filled_through_crossing_pixels": int(
            np.count_nonzero(region & (old_w == 0) & (new_w[..., 3] > 4))
        ),
        "mask": (region, l, t),
    }


def reclaim_attached_strokes(donor, carrier, size, guide_s, guide_w, approved, other, waist_over):
    """Recover a spur still connected to the waistband by an antialiased bridge.

    The independent waist plate supplies *negative* evidence, and the matching shoulder
    plate supplies positive coverage. A subpixel disagreement at a legitimate crossing
    is not evidence that a new garment tip was accidentally attached.
    """
    wr, waist, x, y = donor
    sr, sleeve, u, v = carrier
    l, t = max(x, u), max(y, v)
    r, b = (
        min(x + waist.shape[1], u + sleeve.shape[1]),
        min(y + waist.shape[0], v + sleeve.shape[0]),
    )
    if r <= l or b <= t:
        return None
    cr = np.s_[t:b, l:r]
    wc = np.s_[t - y : b - y, l - x : r - x]
    sc = np.s_[t - v : b - v, l - u : r - u]
    waist_guide = read_pass(
        guide_w, 1 if "right" in wr.tags else 2, size, semantic_tag="sheer_fabric"
    )[..., 3]
    sleeve_guide = read_pass(
        guide_s, 3 if "right" in sr.tags else 4, size, semantic_tag="sheer_fabric"
    )[cr][..., 3]
    band = waist[wc]
    lower = sleeve[sc]
    distance = cv2.distanceTransform((waist_guide <= 2).astype(np.uint8), cv2.DIST_L2, 5)[cr]
    mask = (band[..., 3] > 0) & (waist_guide[cr] <= 2) & (sleeve_guide > 3)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    radius = max(3, round(min(size) * 0.003) * 0.9)
    confirmed = (distance >= radius) & (band[..., 3] > 45) & (sleeve_guide > 30)
    mass = np.bincount(labels.ravel(), weights=confirmed.ravel(), minlength=count)
    valid = mass >= max(12, round(min(size) ** 2 * 0.000006))
    valid[0] = False
    take = valid[labels] & mask
    if not take.any():
        return None
    underneath, above = Image.fromarray(lower), Image.fromarray(band)
    existing = np.asarray(
        Image.alpha_composite(underneath, above)
        if waist_over
        else Image.alpha_composite(above, underneath)
    )
    restored = np.where((other[cr] == 0)[..., None], np.asarray(approved)[cr], existing)
    lower[take] = restored[take]
    band[take] = 0
    return {
        "waist": wr.id,
        "carrier": sr.id,
        "pixels": int(take.sum()),
        "components": [
            {
                "source_rect": [
                    int(l + stats[i, 0]),
                    int(t + stats[i, 1]),
                    int(stats[i, 2]),
                    int(stats[i, 3]),
                ],
                "pixels": int(stats[i, 4]),
                "independent_silhouette_evidence_pixels": int(mass[i]),
            }
            for i in np.flatnonzero(valid)
        ],
        "mask": (take, l, t),
    }
