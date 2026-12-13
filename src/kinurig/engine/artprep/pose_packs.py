"""Paint a new performance pose and register its interchangeable artwork to the neutral rig."""

import asyncio
import fcntl
import hashlib
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..models.schemas import LayoutManifest
from ..packaging.layout_manifest import write_layout_manifest

POSE = "ParamPoseHandFan"
OPEN = "ParamFanOpen"
EDIT = (
    "Production animation key art variation of the EXACT reference painting. Lock the canvas, "
    "scale, head, face, other arm, torso, hips, costume, hair and camera exactly to their reference "
    "pixels. Change ONLY the character's anatomical RIGHT arm (VIEWER'S LEFT). Anchor the same "
    "shoulder. Bend that elbow down and to the left of the waist, bring the hand back up beside "
    "the upper chest, slightly OUTSIDE the shoulder, below chin height. Draw a beautifully "
    "proportioned hand in three-quarter view gripping the brass pivot of a fully OPEN folding "
    "fan, fingers naturally overlapping the grip; retain her exact sleeve, bracelet and manicure. "
    "The single open folding fan is clearly silhouetted against empty space beside her face. "
    "Its radial spokes converge at one pivot at the bottom, its broad decorated arc is above the "
    "closed fingers. Use a classic semicircular concertina fan about 1.2 face widths across, "
    "intricate double-sided silk, fine gilt ribs, a delicate botanical motif in her palette, no "
    "cord or tassel hanging below the hinge. Leave both eyes visible. Paint the newly uncovered "
    "area left by the original hanging hand accurately. Return the entire updated reference crop "
    "at exactly the same framing on transparent canvas. This is an original dance pose."
)
PLATES = [
    "all remaining character artwork after removal of the raised right arm, gripping fingers, and fan",
    "ONLY the bent character's RIGHT arm on the viewer's LEFT, from the shoulder cap through the elbow and forearm including its sleeve and wrist cuff. Stop at the wrist, continue slightly underneath the hand. No hand, torso, hair or fan",
    "ONLY her right hand, the fingers gripping the pivot, little thumb details and wrist skin underneath the cuff. No cuff, forearm or other hand. Remove the entire fan, inpaint the concealed edges where the fingers wrap around its handle. Keep its exact location",
    "ONLY the COMPLETE open folding fan, from its intact pivot at the bottom to the arc above: silk leaf, gilt ribs and handle finished behind the fingers. No hand, jewelry, clothing or other part. Keep exact location, opening and scale",
]


PROP_DETAIL = "Same exact isolated, fully open painted folding silk fan, same canvas, placement, rotation, dimensions and every petal of the painting. It has a defect: some of its thin warm-gold bamboo spokes have been erased in a finger-shaped notch near their common brass pivot, and the bottom handle is partly missing. Restore all those thin structural spokes through the empty central region so that EACH rib now visibly and unbrokenly converges to ONE finely painted round brass pivot; the bamboo slats and dark negative spaces BETWEEN spokes remain beautifully separated. Finish the short closed handle just below the pivot. Keep the external silk leaf completely unchanged. No hand, people, extra ribbons, tassels, shadow or pattern background. Output the one complete prop perfectly registered at the exact same scale and orientation on TRANSPARENT canvas."


async def prepare_fan_art(provider, reference, cache):
    """Checkpoint each paid pass by the approved canvas and recipe; a binding retry is free."""
    digest = hashlib.sha256(reference.tobytes() + (EDIT + str(PLATES)).encode()).hexdigest()
    folder = cache / "poses" / "hand_fan" / digest[:20]
    folder.mkdir(parents=True, exist_ok=True)
    # An agent can start the pose while macro decomposition runs in the Studio worker.
    # Both paths share a paid request and atomically publish the same registered plates.
    with (folder / ".prepare.lock").open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(0.5)
        return await _paint_plates(provider, reference, folder)


async def _paint_plates(provider, reference, folder):
    from ..pipeline import write_json

    alpha = reference.getchannel("A").point(lambda a: 255 if a > 64 else 0)
    bounds = alpha.getbbox()
    if not bounds:
        raise ValueError("执扇美术缺少可见角色")
    width, height = reference.size
    top = max(0, bounds[1] - round((bounds[3] - bounds[1]) * 0.045))
    box = (0, top, width, min(height, top + width))
    ref_path = folder / "reference.png"
    if not ref_path.is_file():
        reference.crop(box).save(ref_path)
    edited = folder / "pose.png"
    if not edited.is_file():
        await provider.edit_expression(ref_path, EDIT, edited, size="2K")
    layers = folder / "layers"
    if not layers.is_dir():
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            dest = Path(tmp) / "layers"
            dest.mkdir()
            with Image.open(edited) as raw:
                frame = raw.convert("RGBA")
                plate = Image.new("RGB", frame.size, "white")
                plate.paste(frame, mask=frame.getchannel("A"))
                plate.save(dest / "input.png")
            await provider.decompose_layers(dest / "input.png", PLATES, dest, "pose_layer", "2K")
            dest.rename(layers)
    prop_input = folder / "prop-detail-input.png"
    completed = folder / "prop-detail.png"
    with (
        Image.open(layers / "pose_layer3.png") as raw,
        Image.open(layers / "pose_layer2.png") as grip,
    ):
        fan = _clean_layer(raw.convert("RGBA"), fabric=True)
        # Real cutouts sometimes already include the fan behind the fingers. Repaint only
        # when the hand-sized area inside the open fan's convex envelope is largely absent.
        frame = fan.copy()
        frame.thumbnail((520, 520), Image.Resampling.LANCZOS)
        alpha = np.asarray(frame.getchannel("A")) > 96
        y, x = np.nonzero(alpha)
        hull = np.zeros(alpha.shape, dtype=np.uint8)
        if not len(x):
            raise ValueError("折扇拆层返回空白扇面")
        cv2.fillConvexPoly(hull, cv2.convexHull(np.column_stack((x, y)).astype(np.int32)), 1)
        fingers = (
            np.asarray(grip.getchannel("A").resize(frame.size, Image.Resampling.LANCZOS)) > 140
        )
        overlap = fingers & hull.astype(bool)
        needs_completion = overlap.any() and float(alpha[overlap].mean()) < 0.42
    if needs_completion and not completed.is_file():
        fan.crop(_square_prop_box(fan)).save(prop_input)
        await provider.edit_expression(prop_input, PROP_DETAIL, completed, size="1K")
    write_json(
        folder / "art.json",
        {
            "canvas": list(reference.size),
            "crop": list(box),
            "source_rgba_sha256": hashlib.sha256(reference.tobytes()).hexdigest(),
            "prop_repainted": completed.is_file(),
        },
    )
    return folder


def _on_white(image):
    plate = Image.new("RGB", image.size, "white")
    plate.paste(image, mask=image.getchannel("A"))
    return cv2.cvtColor(np.asarray(plate), cv2.COLOR_RGB2GRAY)


def _alignment(reference, posed):
    """Fit scale, rotation and translation from unaffected hair, face and far-side costume."""
    size = reference.size
    limit = min(1, 960 / max(size))
    small = (round(size[0] * limit), round(size[1] * limit))
    a, b = [_on_white(im.resize(small, Image.Resampling.LANCZOS)) for im in (reference, posed)]
    mask = np.ones(a.shape, np.uint8) * 255
    mask[round(small[1] * 0.25) :, : round(small[0] * 0.49)] = 0
    sift = cv2.SIFT_create(nfeatures=3500)
    pa, da = sift.detectAndCompute(a, mask)
    pb, db = sift.detectAndCompute(b, mask)
    if da is None or db is None:
        raise ValueError("执扇原画与替换姿势缺少稳定配准点")
    good = [
        m
        for pair in cv2.BFMatcher().knnMatch(db, da, k=2)
        if len(pair) == 2
        for m, n in [pair]
        if m.distance < 0.77 * n.distance
    ]
    if len(good) < 10:
        raise ValueError("执扇姿势与中性原稿的同源特征不足，请复核构图和角色")
    src = np.float32([pb[m.queryIdx].pt for m in good])
    dst = np.float32([pa[m.trainIdx].pt for m in good])
    matrix, accepted = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=3
    )
    if (
        matrix is None
        or accepted.sum() < 10
        or not 0.86 < np.linalg.norm(matrix[0, :2]) < 1.16
        or abs(matrix[0, 1]) > 0.10
    ):
        raise ValueError("执扇姿势与中性原稿的透视或比例差异太大")
    matrix[:, 2] /= limit
    return matrix, int(accepted.sum())


def _clean_layer(image, *, fabric=False):
    from .cleanup import clean_alpha_haze

    pixels = clean_alpha_haze(np.array(image), semantic_tag="sheer_fabric" if fabric else "")
    alpha = pixels[..., 3]
    count, groups, stats, _ = cv2.connectedComponentsWithStats((alpha > 14).astype(np.uint8))
    if count < 2:
        raise ValueError("执扇替换件贴图为空")
    # Keep the painted hand's separated fingertip slivers but discard isolated extraction dust.
    largest = int(stats[1:, cv2.CC_STAT_AREA].max())
    keep = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= max(8, largest * 0.003))
    mask = cv2.dilate(np.isin(groups, keep[keep != 0]).astype(np.uint8), np.ones((5, 5), np.uint8))
    pixels[mask == 0] = 0
    return Image.fromarray(pixels)


def _attach_near_shoulder(arm, neutral, old_position):
    old = np.asarray(neutral.getchannel("A"))
    ys, xs = np.nonzero(old > 96)
    # Sample the cap, away from the line-art's antialiased outermost rows.
    first = int(ys.min())
    # A trailing sleeve can reach the floor. Estimate shoulder registration within anatomical
    # upper-arm proportions even when a supplied neutral plate contains the full silk train.
    height = min(int(np.ptp(ys)), max(12, round(min(arm.size) * 0.44)))
    top_range = (ys >= first + round(height * 0.02)) & (ys <= first + round(height * 0.065))
    x = old_position[0] + float(np.median(xs[top_range]))
    y = old_position[1] + first
    new = np.asarray(arm.getchannel("A"))
    py, px = np.nonzero(new > 96)
    zone = (abs(px - x) < max(12, height * 0.15)) & (abs(py - y) < max(10, height * 0.11))
    if not zone.any():
        raise ValueError("替换件的肩部无法与原手臂连接，请重画姿势")
    ty = py[zone].min()
    newcap = zone & (py >= ty + round(height * 0.02)) & (py <= ty + round(height * 0.065))
    if not newcap.any():
        raise ValueError("替换臂缺少连续肩关节")
    dx, dy = round(x - np.median(px[newcap])), round(y - ty)
    if np.hypot(dx, dy) > height * 0.13:
        raise ValueError("替换臂肩部偏离原图太远")
    return dx, dy


def _square_prop_box(fan):
    x, y, r, b = fan.getbbox()
    size = round(max(r - x, b - y) * 1.22)
    left, top = (r + x) // 2 - size // 2, (b + y) // 2 - size // 2
    return (left, top, left + size, top + size)


def _complete_under_grip(fan, hand, detail):
    # An inpainted silk leaf must never overwrite the picture the artist approved.
    # Take only previously absent pigment beneath the fingers from the registered prop redraw.
    original = _clean_layer(fan, fabric=True)
    box = _square_prop_box(original)
    leaf = original.crop(box)
    try:
        affine, points = _alignment(leaf, detail)
    except ValueError:
        # Fans with a single colour and few painted motifs can have too few SIFT points.
        # Their contour is still measurable independently on the unchanged unoccluded leaf.
        before = _on_white(leaf)
        after = _on_white(detail.resize(leaf.size, Image.Resampling.LANCZOS))
        confidence, direct = cv2.findTransformECC(
            before,
            after,
            np.eye(2, 3, dtype=np.float32),
            cv2.MOTION_EUCLIDEAN,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5),
        )
        if confidence < 0.78 or abs(direct[0, 1]) > 0.12:
            raise ValueError("补画的扇柄与原扇面无法可靠配准")
        affine, points = cv2.invertAffineTransform(direct), 0
    fill = detail.resize(leaf.size, Image.Resampling.LANCZOS).transform(
        leaf.size,
        Image.Transform.AFFINE,
        tuple(cv2.invertAffineTransform(affine).ravel()),
        Image.Resampling.BICUBIC,
    )
    hand_alpha = np.asarray(hand.crop(box).getchannel("A"))
    radius = max(2, round(leaf.width * 0.012))
    covered = cv2.dilate(
        (hand_alpha > 42).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)),
    )
    inp = np.array(fill)
    inp[..., 3] *= covered
    changed = int(np.count_nonzero((inp[..., 3] > 80) & (np.asarray(leaf.getchannel("A")) < 32)))
    under = Image.fromarray(inp)
    under.alpha_composite(leaf)
    original.paste(under, box[:2])
    return original, {"matched_landmarks": points, "new_pixels_behind_grip": changed}


def _preserve_cuff(arm, hand, target):
    # The arm has a painted wrist cuff and the grip includes its hidden wrist skin.
    # Keep the cuff exposed wherever its actual authored colour agrees with the pose reference.
    union = hand.getbbox()
    if not union:
        return
    wrist, grip, goal = [np.asarray(im.crop(union)).astype(np.int16) for im in (arm, hand, target)]
    visible = (wrist[..., 3] > 100) & (grip[..., 3] > 22)
    difference = np.abs(grip[..., :3] - goal[..., :3]).mean(axis=2) - np.abs(
        wrist[..., :3] - goal[..., :3]
    ).mean(axis=2)
    erase = np.clip((difference - 6) / 14, 0, 1) * visible
    alpha = grip[..., 3] * (1 - cv2.GaussianBlur(erase, (3, 3), 0))
    grip[..., 3] = np.rint(alpha)
    hand.paste(Image.fromarray(grip.astype(np.uint8)), union[:2])


def _pin_at_grip(fan, hand):
    """Locate the pin where painted ribs converge inside the fingers, at any fan angle."""
    w, h = fan.size
    scale = min(1, 480 / max(w, h))
    dims = (max(1, round(w * scale)), max(1, round(h * scale)))
    rgba = fan.resize(dims, Image.Resampling.LANCZOS)
    fan_mask = np.asarray(rgba.getchannel("A")) > 88
    hand_mask = np.asarray(hand.getchannel("A").resize(dims, Image.Resampling.LANCZOS)) > 72
    size = max(dims)
    distance = cv2.distanceTransform((~hand_mask).astype(np.uint8), cv2.DIST_L2, 5)
    ys, xs = np.nonzero(fan_mask & (distance < max(3, size * 0.065)))
    if len(xs) == 0:
        raise ValueError("扇柄与握持手错位，请复核两张独立贴图")
    # Score straight ribs by their directions. Parallel silk trim gets a single vote.
    edges = cv2.Canny(_on_white(rgba), 48, 130)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        max(12, round(size * 0.09)),
        minLineLength=max(8, round(size * 0.13)),
        maxLineGap=max(2, round(size * 0.035)),
    )
    bins = np.zeros((18, len(xs)), dtype=np.float32)
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            dx, dy = x2 - x1, y2 - y1
            length = np.hypot(dx, dy)
            normal_distance = np.abs(dx * (ys - y1) - dy * (xs - x1)) / length
            angle_bin = int(np.degrees(np.arctan2(dy, dx)) % 180 // 10)
            vote = np.exp(-0.5 * (normal_distance / max(1.6, size * 0.011)) ** 2)
            bins[angle_bin] = np.maximum(bins[angle_bin], vote * min(1, length / (size * 0.36)))
    cx, cy = np.median(xs), np.median(ys)
    score = bins.sum(axis=0) - np.hypot(xs - cx, ys - cy) / size - distance[ys, xs] / size
    best = score >= score.max() - 0.065
    return float(np.median(xs[best]) / scale), float(np.median(ys[best]) / scale)


def split_fan_blades(fan, hand):
    """Extract real pleats and their common hinge from the registered open-fan plate."""
    rgba = np.asarray(fan)
    alpha = rgba[..., 3]
    hand_visible = np.any(np.asarray(hand.getchannel("A")) > 80)
    yy, xx = np.nonzero(alpha > 96)
    if len(xx) < 64 or not hand_visible:
        raise ValueError("扇面或握持手缺乏有效像素")
    left, top, right, bottom = int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)
    w, h = right - left, bottom - top
    if w < 16 or h < 12 or w / h < 0.64:
        raise ValueError("展开的折扇缺少可识别的扇面")
    bounds = (left, top, right, bottom)
    pin_x, pin_y = _pin_at_grip(fan.crop(bounds), hand.crop(bounds))
    hinge = (left + pin_x, top + pin_y)
    crop = rgba[top:bottom, left:right]
    y, x = np.indices(crop.shape[:2])
    x = x + left - hinge[0]
    y = y + top - hinge[1]
    angle = np.degrees(np.arctan2(x, -y))
    radius = np.hypot(x, y)
    outside = (crop[..., 3] > 96) & (radius > radius[crop[..., 3] > 96].max() * 0.55)
    mid = np.angle(np.exp(1j * np.radians(angle[outside])).mean(), deg=True)
    angle = (angle - mid + 180) % 360 - 180 + mid
    start, end = np.quantile(angle[outside], [0.001, 0.999])
    spread = float(end - start)
    if spread < 48 or spread > 200:
        raise ValueError(f"折扇扇骨的展开角 {spread:.1f}° 与握点不一致")
    count = min(11, max(7, round(spread / 15)))
    edges = np.linspace(start, end, count + 1)
    groups = np.digitize(angle, edges[1:-1])
    blades = []
    for i in range(count):
        # One source-pixel guard covers texture filtering at a straight rib seam.
        region = cv2.dilate((groups == i).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        tile = crop.copy()
        tile[~region] = 0
        piece = Image.fromarray(tile)
        bbox = piece.getbbox()
        if bbox is None:
            raise ValueError("折扇包含空白扇骨")
        direction = (edges[i] + edges[i + 1]) / 2
        blades.append(
            (piece.crop(bbox), (left + bbox[0], top + bbox[1]), float((mid - direction) * 0.89))
        )
    return hinge, blades


def _shared_drape(layer, folder, reference, target, target_box, arm):
    """Keep an unchanged free length attached to its original physics and erase duplicate paint."""
    x, y = round(layer.rect.left), round(layer.rect.top)
    w, h = round(layer.rect.width), round(layer.rect.height)
    rect = (x, y, x + w, y + h)
    with Image.open(folder / layer.image.path) as image:
        drape = np.array(image.convert("RGBA").resize((w, h), Image.Resampling.LANCZOS))
    # Compare the independently drawn positions on black and white, including translucent silk.
    ref = np.asarray(reference.crop(rect)).astype(np.float32)
    changed = np.asarray(
        target.crop(
            (x - target_box[0], y - target_box[1], x + w - target_box[0], y + h - target_box[1])
        )
    ).astype(np.float32)
    delta_alpha = np.abs(ref[..., 3] - changed[..., 3])
    delta_rgb = np.abs(
        ref[..., :3] * ref[..., 3:] / 255 - changed[..., :3] * changed[..., 3:] / 255
    )
    error = (delta_rgb.sum(axis=2) + delta_alpha) / 4
    iy, ix = np.ogrid[:h, :w]
    visible_crop = (
        (iy + y >= target_box[1])
        & (iy + y < target_box[3])
        & (ix + x >= target_box[0])
        & (ix + x < target_box[2])
    )
    free = visible_crop & (iy > h * 0.45) & (drape[..., 3] > 45) & (ref[..., 3] > 48)
    fraction = float(np.mean(error[free] < 25)) if free.sum() >= 64 else 0
    record = {
        "layer": layer.id,
        "source_pixels": int(free.sum()),
        "unchanged_fraction": round(fraction, 4),
        "shared": fraction >= 0.72,
    }
    if record["shared"]:
        sleeve = np.array(arm.crop(rect))
        # New forearm/finger silhouettes differ from the source. The newly exposed area
        # behind the old hand can also differ and is kept on the new sleeve.
        color_distance = np.abs(sleeve[..., :3].astype(float) - drape[..., :3]).mean(axis=2)
        # Opaque forearm and cuff pixels already cover the neutral silk. Removing
        # them would punch fabric-shaped holes through the raised limb.
        duplicate = (
            visible_crop
            & (error < 21)
            & (color_distance < 67)
            & (drape[..., 3] > 12)
            & (sleeve[..., 3] < 210)
        )
        coverage = cv2.GaussianBlur(duplicate.astype(np.float32), (3, 3), 0.65)
        coverage[sleeve[..., 3] >= 235] = 0
        sleeve[..., 3] = np.rint(sleeve[..., 3] * (1 - coverage)).astype(np.uint8)
        arm.paste(Image.fromarray(sleeve), (x, y))
    return record


def _crossing_arm(arm, owner, neutral_ids, layout, folder, target, target_box):
    """Read which side of a crossing the independently painted pose puts the raised forearm on."""
    from ..packaging.psd_builder import visible_in_neutral_pose

    rect = arm.getbbox()
    x, y, right, bottom = rect
    tile = arm.crop(rect)
    behind = Image.new("RGBA", tile.size)
    above = Image.new("RGBA", tile.size)
    surface = behind
    groups = {row.path: row for row in layout.groups}
    for row in layout.layers:
        if row.id == owner.id:
            surface = above
        if row.reference or row.id in neutral_ids or not visible_in_neutral_pose(row):
            continue
        opacity = row.opacity
        parts = (row.group or "").split("/")
        for depth in range(1, len(parts) + 1):
            if group := groups.get("/".join(parts[:depth])):
                opacity *= group.opacity if group.visible else 0
        if opacity <= 0:
            continue
        r = row.rect
        if r.left >= right or r.top >= bottom or r.left + r.width <= x or r.top + r.height <= y:
            continue
        with Image.open(folder / row.image.path) as photo:
            part = photo.convert("RGBA").resize(
                (round(r.width), round(r.height)), Image.Resampling.LANCZOS
            )
        if opacity < 1:
            part.putalpha(part.getchannel("A").point(lambda v, opacity=opacity: round(v * opacity)))
        surface.alpha_composite(part, (round(r.left) - x, round(r.top) - y))
    under = Image.alpha_composite(Image.alpha_composite(behind, tile), above)
    over = Image.alpha_composite(Image.alpha_composite(behind, above), tile)
    goal = target.crop(
        (x - target_box[0], y - target_box[1], right - target_box[0], bottom - target_box[1])
    )

    def rgb(image):
        rgba = np.asarray(image).astype(np.float32)
        return rgba[..., :3] * (rgba[..., 3:] / 255) + 128 * (1 - rgba[..., 3:] / 255)

    intended, under, over = map(rgb, (goal, under, over))
    before_error = np.abs(intended - under).mean(axis=2)
    after_error = np.abs(intended - over).mean(axis=2)
    swung = np.abs(under - over).mean(axis=2) > 16
    alpha = np.asarray(tile.getchannel("A"))
    trusted = (alpha > 132) & swung & (np.asarray(goal.getchannel("A")) > 132)
    front = trusted & (after_error + 8 < before_error)
    rear = trusted & (before_error + 8 < after_error)
    support = {"foreground_votes": int(front.sum()), "background_votes": int(rear.sum())}
    if not front.any() or front.sum() < max(24, int(np.sum(alpha > 128) * 0.001)):
        return None, support

    # Give a moving pearl or an errant hair space to move behind the forearm. Mark a
    # continuous neighbourhood of each confirmed crossing, clipped by opposing evidence.
    def distance(mask):
        return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)

    to_front = distance(front)
    radius = max(5, min(tile.size) * 0.10)
    lift = (to_front < radius) & (to_front + 1 < distance(rear))
    front_tile = np.array(tile)
    front_tile[..., 3][~lift] = 0
    lower_tile = np.array(tile)
    lower_tile[..., 3][lift] = 0
    arm.paste(Image.fromarray(lower_tile), (x, y))
    high = Image.new("RGBA", arm.size)
    high.alpha_composite(Image.fromarray(front_tile), (x, y))
    support["neutral_crossing_mae"] = round(float(before_error[front].mean()), 2)
    support["posed_crossing_mae"] = round(float(after_error[front].mean()), 2)
    return high, support


def _metal_glint(piece, offset, hinge, radius):
    """Lift the fan's own warm metal pigment into a small separate specular plate."""
    rgba = np.array(piece)
    rgb = rgba[..., :3].astype(np.float32)
    y, x = np.ogrid[: piece.height, : piece.width]
    reach = np.hypot(x + offset[0] - hinge[0], y + offset[1] - hinge[1]) / radius
    # Two thin bands catch the embossed guard and the real tips of the gilt ribs.
    bands = np.maximum(
        np.exp(-0.5 * ((reach - 0.43) / 0.11) ** 2),
        0.9 * np.exp(-0.5 * ((reach - 0.945) / 0.045) ** 2),
    )
    warm = np.minimum(
        np.clip((rgb[..., 0] - rgb[..., 2] - 13) / 30, 0, 1),
        np.clip((rgb[..., 1] - rgb[..., 2] - 3) / 15, 0, 1),
    )
    strength = bands * warm * (rgba[..., 3] / 255)
    if np.sum(strength > 0.22) < 12:
        return None
    metal = rgb[strength > 0.22]
    gold = np.percentile(metal, 76, axis=0)
    glint_color = np.array([255, 250, 232]) * 0.85 + 0.15 * gold
    rgba[..., :3] = np.rint(0.16 * rgb + 0.84 * glint_color)
    rgba[..., 3] = np.where(strength > 0.09, np.rint(255 * strength), 0).astype(np.uint8)
    return Image.fromarray(rgba)


def install_fan(layout_path, art_dir):
    from ..pipeline import write_json

    layout = LayoutManifest.model_validate_json(layout_path.read_bytes())
    out = layout_path.parent
    packet = out / "pose-packs.json"
    packs = json.loads(packet.read_bytes())["packs"] if packet.is_file() else {}
    if previous := packs.get("hand_fan"):
        owned = {
            previous["arm"],
            previous["hand"],
            *previous.get("foreground_arm", []),
            *(leaf["layer"] for leaf in previous["blades"]),
            *(glint["layer"] for glint in previous.get("glints", [])),
        }
        layout.layers = [l for l in layout.layers if l.id not in owned]
        for layer in layout.layers:
            if (
                layer.id in previous["neutral"]
                and layer.variant
                and layer.variant.parameter == previous["pose_parameter"]
            ):
                layer.variant = None
    source = next((l for l in layout.layers if l.reference), None)
    owners = [
        l
        for l in layout.layers
        if not l.reference and {"arm", "right"} <= set(l.tags) and l.variant is None
    ]
    if len(owners) != 1 or not source:
        raise ValueError("执扇需要已分离的角色右臂和原画参考层")
    owner = owners[0]
    meta = json.loads((art_dir / "art.json").read_bytes())
    size = (layout.canvas.width, layout.canvas.height)
    if list(size) != meta["canvas"]:
        raise ValueError("执扇姿势的画布与中性画布不一致")
    with Image.open(out / source.image.path) as original:
        reference = original.convert("RGBA")
        if hashlib.sha256(reference.tobytes()).hexdigest() != meta["source_rgba_sha256"]:
            raise ValueError("执扇姿势使用的原画已变化")
    box = meta["crop"]
    dims = (box[2] - box[0], box[3] - box[1])
    layers = art_dir / "layers"
    with (
        Image.open(art_dir / "reference.png") as original,
        Image.open(art_dir / "pose.png") as posed,
    ):
        affine, features = _alignment(original.convert("RGBA"), posed.convert("RGBA"))
    result = []
    transform = tuple(cv2.invertAffineTransform(affine).ravel())
    # Keep the artist's actual painted target independent of the extracted replacement pieces.
    # It can be reviewed again after later edits or recompilation of the mesh.
    with Image.open(art_dir / "pose.png") as opened:
        target = (
            opened.convert("RGBA")
            .resize(dims, Image.Resampling.LANCZOS)
            .transform(dims, Image.Transform.AFFINE, transform, Image.Resampling.BICUBIC)
        )
    proof = Image.new("RGBA", size)
    proof.alpha_composite(target, (box[0], box[1]))
    proof.thumbnail((960, 1280), Image.Resampling.LANCZOS)
    proof.save(out / "fan-pose-reference.png")
    with (
        Image.open(layers / "pose_layer2.png") as raw_hand,
        Image.open(layers / "pose_layer3.png") as raw_fan,
    ):
        grip = _clean_layer(raw_hand.convert("RGBA"))
        detail_file = art_dir / "prop-detail.png"
        if detail_file.is_file():
            with Image.open(detail_file) as detail:
                filled_fan, prop_registration = _complete_under_grip(
                    raw_fan.convert("RGBA"), grip, detail.convert("RGBA")
                )
        else:
            filled_fan = _clean_layer(raw_fan.convert("RGBA"), fabric=True)
            prop_registration = {"new_pixels_behind_grip": 0, "original_complete": True}
    with Image.open(layers / "pose_layer1.png") as raw_arm:
        sleeve = _clean_layer(raw_arm.convert("RGBA"), fabric=True)
    for raw in (sleeve, grip, filled_fan):
        tile = raw.resize(dims, Image.Resampling.LANCZOS).transform(
            dims, Image.Transform.AFFINE, transform, Image.Resampling.BICUBIC
        )
        result.append(tile)
    _preserve_cuff(result[0], result[1], target)
    for i, tile in enumerate(result):
        plate = Image.new("RGBA", size)
        plate.alpha_composite(tile, (box[0], box[1]))
        result[i] = plate
    with Image.open(out / owner.image.path) as im:
        neutral = im.convert("RGBA").resize(
            (round(owner.rect.width), round(owner.rect.height)), Image.Resampling.LANCZOS
        )
    shift = _attach_near_shoulder(result[0], neutral, (owner.rect.left, owner.rect.top))
    posed = []
    for plate in result:
        moved = Image.new("RGBA", size)
        moved.alpha_composite(plate, shift)
        posed.append(moved)
    arm, hand, fan = posed
    # The alternate drawing can include its own long shoulder silk. Hide that shoulder's
    # neutral drape only when the new-painted sleeve actually extends well below its wrist.
    neutral_ids = [owner.id]
    drapes = []
    arm_box, hand_box = arm.getbbox(), hand.getbbox()
    if arm_box[3] > hand_box[3] + size[1] * 0.15:
        for layer in layout.layers:
            if (
                "ShoulderSilk" in (layer.group or "").split("/")
                and {"ribbon", "right"} <= set(layer.tags)
                and layer.variant is None
            ):
                support = _shared_drape(layer, out, reference, target, box, arm)
                drapes.append(support)
                if not support["shared"]:
                    neutral_ids.append(layer.id)
    foreground_arm, depth_evidence = _crossing_arm(
        arm, owner, neutral_ids, layout, out, target, box
    )
    hinge, blades = split_fan_blades(fan, hand)
    additions = []

    def add(id_, title, image, offset, group):
        bbox = image.getbbox()
        if not bbox:
            raise ValueError("姿势材料为空 " + title)
        part = image.crop(bbox)
        rel = "parts/" + id_ + ".png"
        part.save(out / rel)
        additions.append(
            {
                "id": id_,
                "name": title,
                "group": "Body/Poses/HandFan/" + group,
                "tags": ["top"],
                "variant": {"type": "switch", "parameter": POSE, "switch_id": 1},
                "image": {"path": rel, "width": part.width, "height": part.height},
                "rect": {
                    "left": offset[0] + bbox[0],
                    "top": offset[1] + bbox[1],
                    "width": part.width,
                    "height": part.height,
                },
            }
        )

    add("pose_fan_arm_r", "Fan pose · sleeve and arm", arm, (0, 0), "Arm")
    foreground = []
    if foreground_arm is not None:
        foreground.append("pose_fan_forearm_r")
        add(foreground[0], "Fan pose · forearm over accessories", foreground_arm, (0, 0), "Arm")
    blade_info = []
    for i, (image, offset, rotation) in enumerate(blades):
        id_ = f"pose_fan_leaf_{i + 1:02d}"
        add(id_, f"Silk fan · pleat {i + 1:02d}", image, offset, "Pleats")
        blade_info.append({"layer": id_, "closed_rotation": rotation})
    fy, fx = np.nonzero(np.asarray(fan.getchannel("A")) > 100)
    radius = np.quantile(np.hypot(fx - hinge[0], fy - hinge[1]), 0.995)
    highlights = []
    for i in range(1, len(blades), 2):
        image, offset, _ = blades[i]
        pigment = _metal_glint(image, offset, hinge, radius)
        if pigment is not None:
            key = f"pose_fan_gilt_{i + 1:02d}"
            add(
                key,
                f"Gilt fan · reflection {i + 1:02d}",
                pigment,
                offset,
                "Gilt",
            )
            highlights.append({"layer": key, "blade": blade_info[i]["layer"]})
    add("pose_fan_grip_r", "Fan pose · gripping fingers", hand, (0, 0), "Hand")
    doc = layout.model_dump(exclude_none=True)
    neutral_index = next(i for i, layer in enumerate(doc["layers"]) if layer.get("id") == owner.id)
    for layer in doc["layers"]:
        if layer.get("id") in neutral_ids:
            layer["variant"] = {"type": "switch", "parameter": POSE, "switch_id": 0}
    # Keep the replacement shoulder under the same front hair and bodice trim as its original.
    # The held prop and gripping fingers can pass over the chest or cheek.
    doc["layers"].insert(neutral_index + 1, additions[0])
    doc["layers"].extend(additions[1:])
    write_layout_manifest(LayoutManifest.model_validate(doc), layout_path)
    manifest = {
        "version": 1,
        "packs": {
            "hand_fan": {
                "neutral": neutral_ids,
                "arm": "pose_fan_arm_r",
                "hand": "pose_fan_grip_r",
                "foreground_arm": foreground,
                "occlusion": depth_evidence,
                "blades": blade_info,
                "glints": highlights,
                "hinge": hinge,
                "pose_parameter": POSE,
                "opening_parameter": OPEN,
                "matched_landmarks": features,
                "prop_completion": prop_registration,
                "shoulder_silk": drapes,
                "shoulder_registration_px": shift,
                "target_crop": list(box),
            }
        },
    }
    if packet.is_file():
        existing = json.loads(packet.read_bytes())
        existing["packs"].update(manifest["packs"])
        manifest = existing
    write_json(packet, manifest)
    return manifest
