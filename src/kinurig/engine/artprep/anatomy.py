"""Registered material passes. Layers are inserted in painter order, independently of their filenames."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter

from .cleanup import clean_alpha_haze
from .drapery import separate_shared_hem, skirt_and_tails, split_skirt_depth
from .joints import shoulder_socket
from .split_lr import split_bilateral_layer


def read_pass(folder, index, size, *, semantic_tag=""):
    with Image.open(Path(folder) / f"layer{index}.png") as image:
        if image.size != size:
            if abs(image.width / image.height - size[0] / size[1]) > 0.01:
                raise ValueError("精拆结果宽高比变化，需要重新配准")
            image = image.resize(size, Image.Resampling.LANCZOS)
        rgba = np.array(image.convert("RGBA"))
        if np.all(rgba[..., 3] > 245):
            if np.all(rgba[..., :3] >= 248):
                return np.zeros_like(rgba)
            raise ValueError(f"{folder.name}/layer{index}.png 缺少透明背景，需复核精拆结果")
        return clean_alpha_haze(rgba, semantic_tag=semantic_tag)


def split_jaw(face):
    """Follow the inked chin on a blank skin plate. Short plates already ending at the jaw pass through."""
    bounds = Image.fromarray(face).getbbox()
    if not bounds:
        raise ValueError("脸部底色为空，需复核头部拆层")
    x, t, r, b = bounds
    w, h = r - x, b - t
    gray = cv2.cvtColor(face[..., :3], cv2.COLOR_RGB2GRAY)
    cx = (x + r) // 2
    widths = []
    for y in np.linspace(t + 0.80 * h, b - max(2, 0.025 * h), 9).astype(int):
        row = face[y, x:r, 3] > 96
        middle = cx - x
        if not row[middle]:
            widths.append(0)
            continue
        left = np.flatnonzero(~row[:middle])
        right = np.flatnonzero(~row[middle:])
        widths.append((middle + right[0] if right.size else w) - (left[-1] + 1 if left.size else 0))
    # A blank head plate that converges to a chin already ends at the jaw. The dark
    # nose and lip shadows above it must never be used to cut off the lower face.
    if (
        widths[-1] < w * 0.33
        and widths[0] - widths[-1] > w * 0.20
        and max(np.diff(widths)) < w * 0.05
    ):
        return face, None
    yy = np.arange(t + int(0.60 * h), b - 4)
    if not len(yy):
        return face, None
    # A darker chin stroke above opaque neck skin, as distinct from a silhouette edge.
    eligible = (face[yy, cx, 3] > 180) & (face[yy + 3, cx, 3] > 160)
    strength = gray[yy - 3, cx].astype(float) - gray[yy, cx]
    if not eligible.any() or np.max(strength[eligible]) < 26:
        return face, None
    middle = int(yy[np.argmax(np.where(eligible, strength, -1000))])
    boundary = np.full(face.shape[1], middle)
    for step in (-1, 1):
        last = middle
        for xx in range(cx, x - 1 if step < 0 else r, step):
            rows = np.arange(max(t, last - 3), min(b, last + 3) + 1)
            rows = rows[rows < face.shape[0]]
            ink = gray[rows, xx].astype(float) + abs(rows - last) * 4
            ink[face[rows, xx, 3] < 64] = 400
            if ink.min() < 170:
                last = int(rows[ink.argmin()])
            boundary[xx] = last
    boundary = median_filter(boundary, size=5)
    y = np.arange(face.shape[0])[:, None]
    head = face.copy()
    head[y > boundary + 1] = 0
    neck = np.where((y > boundary)[..., None], face, 0)
    # Extend neck skin under the chin; its lower end stays behind the collar.
    columns = np.arange(cx - int(w * 0.17), cx + int(w * 0.17) + 1)
    for xx in columns:
        edge = min(b - 1, boundary[xx] + 4)
        if face[edge, xx, 3] > 128:
            neck[max(0, edge - round(w * 0.16)) : edge, xx] = face[edge, xx]
    neck[: max(0, middle - round(0.16 * w))] = 0
    return head, neck


def add_pair(add, name, rgba, tags, group, center):
    for suffix, side, part in zip(
        ("l", "r"), ("left", "right"), split_bilateral_layer(rgba, center), strict=True
    ):
        if np.any(part[..., 3]):
            add(name + "_" + suffix, part, tags + " " + side, group)


def _limb_pair(folder, indices, size, center):
    """Read independently completed left/right limbs, even when their fingers touch in the source."""
    members = [read_pass(folder, i, size) for i in indices]
    positions = []
    for member in members:
        ink = member[..., 3] > 48
        _y, x = np.nonzero(ink)
        if x.size < max(16, size[0] * size[1] * 0.0002):
            raise ValueError("全身材料中缺少可绑定的独立肢体，请检查 limbs 精拆")
        positions.append(float(np.median(x)))
    members = [members[i] for i in np.argsort(positions)[::-1]]
    first, second = [member[..., 3] > 96 for member in members]
    overlap = np.count_nonzero(first & second) / max(1, min(first.sum(), second.sum()))
    if overlap > 0.35 or max(positions) <= center or min(positions) >= center:
        raise ValueError("左右肢体拆层重合或位置错误，请复核 limbs 独立贴图")
    return members


def _detached_pieces(rgba):
    alpha = rgba[..., 3]
    silhouette = alpha > 2
    connected = cv2.dilate(silhouette.astype(np.uint8), np.ones((5, 5), np.uint8))
    count, labels = cv2.connectedComponents(connected)
    if count <= 2:
        if silhouette.any():
            yield rgba
        return
    painted = np.bincount(labels[alpha > 32], minlength=count)
    minimum = max(8, round(painted[1:].sum() * 0.001))
    anchors = painted >= minimum
    anchors[0] = False
    if not anchors.any():
        yield rgba
        return
    owners = labels
    if not anchors[1:].all():
        # A disconnected glint belongs to the nearest actual ornament. Testing the
        # dilated area alone used to turn a single pixel into a separate model part.
        _, nearest = cv2.distanceTransformWithLabels(
            (~anchors[labels]).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP
        )
        remap = np.zeros(int(nearest.max()) + 1, np.int32)
        seeded = anchors[labels]
        remap[nearest[seeded]] = labels[seeded]
        owners = remap[nearest]
    for component in np.flatnonzero(anchors):
        yield np.where(((owners == component) & (alpha > 0))[..., None], rgba, 0)


def _hanging_ornament(item, box):
    """Recognise an isolated narrow attachment carrying a wider, vertically suspended drop."""
    left, top, right, bottom = box
    h, w = bottom - top, right - left
    if h < max(12, item.shape[0] * 0.021) or h < 1.8 * w:
        return False
    widths = (item[top:bottom, left:right, 3] > 32).sum(axis=1)
    root = widths[: max(2, round(h * 0.36))]
    drop = widths[round(h * 0.46) :]
    if not root.any() or not drop.any():
        return False
    return np.percentile(drop[drop > 0], 76) > 1.5 * np.percentile(root[root > 0], 58)


def split_suspended_drop(item):
    """A long free drop below a broad brooch pivots at its own narrow attachment."""
    x, y, r, b = Image.fromarray(item).getbbox()
    crop = item[y:b, x:r]
    ink = crop[..., 3] > 64
    h, w = ink.shape
    if h < 70 or w < 48:
        return None
    spans = np.where(ink.any(axis=1), w - ink.argmax(axis=1) - ink[:, ::-1].argmax(axis=1), 0)
    widths = median_filter(spans, size=max(3, round(h * 0.012) | 1))
    lower = widths[round(h * 0.80) : round(h * 0.97)]
    scale = np.percentile(lower[lower > 0], 88) if (lower > 0).any() else 0
    if scale < 4 or scale > 0.17 * w:
        return None
    broad = np.flatnonzero(widths > max(0.24 * w, scale * 2.8))
    if not len(broad) or broad[-1] < h * 0.24:
        return None
    seam = int(broad[-1] + 1)
    tail = ink[seam:]
    rows, cols = np.nonzero(tail)
    if not len(rows) or h - seam < max(scale * 2.9, h * 0.17):
        return None
    if np.ptp(cols) > min(w * 0.28, 2.4 * scale) or np.count_nonzero(tail.any(axis=1)) < 0.93 * len(
        tail
    ):
        return None
    # Follow the isolated lobe upward. The central droplet is often already separate
    # for dozens of rows while the last lateral drapes of chain still flank it.
    axis = float(np.median(cols))
    for yy in range(seam - 1, max(0, seam - round(h * 0.20)), -1):
        inside = np.flatnonzero(ink[yy] & (np.abs(np.arange(w) - axis) < 0.70 * scale))
        if not len(inside) or np.ptp(inside) > 0.89 * scale:
            break
        axis = float(np.median(inside))
        seam = yy
    child = np.zeros_like(item)
    # Trace the painted component. A slice through the whole canvas would accidentally
    # take the tips of the broad chain along when it is still visible beside the drop.
    window = np.abs(np.arange(w) - axis) <= max(1.4 * scale, np.ptp(cols))
    selected = (crop[..., 3] > 0) & window[None, :] & (np.arange(h)[:, None] >= seam)
    count, comp, _, _ = cv2.connectedComponentsWithStats(selected.astype(np.uint8))
    if count <= 1:
        return None
    key = np.bincount(comp[round(h * 0.86) :][selected[round(h * 0.86) :]]).argmax()
    selected &= comp == key
    child[y:b, x:r][selected] = crop[selected]
    stationary = item.copy()
    stationary[y:b, x:r][selected] = 0
    return stationary, child


def split_ankle(limb):
    """A separate foot pivots at the narrow ankle; a long boot shaft stays on the shin."""
    l, t, r, b = Image.fromarray(limb).getbbox()
    material = limb[t:b, l:r]
    opaque = material[..., 3] > 96
    h, _w = opaque.shape
    widths = opaque.sum(axis=1)
    candidates = np.arange(round(0.78 * h), min(h - 2, round(0.925 * h)))
    if h < 34 or not candidates.size or not (widths[candidates] > 3).any():
        return limb, None
    candidates = candidates[widths[candidates] > 3]
    smooth = median_filter(widths.astype(float), size=max(3, round(h * 0.022) | 1))
    # Flat-front sandals or a foreshortened foot may span several equally narrow rows.
    # A weak anatomical prior chooses the ankle above the instep within that plateau.
    score = smooth[candidates] + np.abs(candidates / h - 0.86) * np.max(smooth[candidates]) * 0.55
    ankle = int(candidates[np.argmin(score)])
    foot = np.zeros_like(limb)
    foot[t + ankle : b, l:r] = material[ankle:]
    shaft = limb.copy()
    shaft[t + ankle :] = 0
    # Extend the foot upward with its own ankle colour, underneath the shin. The nearest
    # fully visible row supplies the same leather or skin when a tilted ankle opens.
    span = max(2, round(min(h * 0.028, widths[ankle] * 0.24)))
    for y in range(max(0, ankle - span), ankle):
        row = min(h - 1, ankle + (ankle - y) // 2)
        under = (material[y, :, 3] == 255) & opaque[row]
        foot[t + y, l:r][under] = material[row, under]
    return shaft, foot


def add_head_ornaments(add, rgba, face_box):
    """An ear drop follows the ear hinge while a tiara or hairpin follows the scalp."""
    l, t, r, b = face_box
    face_w, face_h = r - l, b - t
    centre = (l + r) / 2
    for n, item in enumerate(_detached_pieces(rgba), 1):
        x, y, end, bottom = Image.fromarray(item).getbbox()
        mid = (x + end) / 2
        side = "left" if mid > centre else "right"
        if (
            abs(mid - centre) > face_w * 0.29
            and t + face_h * 0.38 < y < b + face_h * 0.14
            and end - x < face_w * 0.40
            and bottom - y >= (end - x) * 0.85
        ):
            add(
                f"earring_{n}",
                item,
                "ear accessory pendant " + side,
                "Head/Accessories/SwingRibbon",
            )
        else:
            tags = "headwear" + (" " + side if not x <= centre <= end else "")
            if _hanging_ornament(item, (x, y, end, bottom)):
                add(f"ornament_{n}", item, tags, "Head/Accessories/SwingRibbon")
            else:
                add(f"ornament_{n}", item, tags, "Head/Accessories")


def separate_ear_drops(face):
    """Lift hanging ear jewellery that a decomposition placed on its blank skin plate.

    At earlobe height an attached stud belongs to the ear. Below that attachment the
    hanging metal and the cheek usually have a transparent gap, even in the same large
    connected component. Following that gap preserves the painted jaw exactly.
    """
    box = Image.fromarray(face).getbbox()
    if not box:
        return face, []
    left, top, right, bottom = box
    h, w = bottom - top, right - left
    solid = face[top:bottom, left:right, 3] > 24
    centre = w // 2
    base = face.copy()
    drops = []
    for side in ("left", "right"):
        ink = solid[:, ::-1] if side == "left" else solid
        mask = np.zeros(ink.shape, bool)
        for y in range(round(h * 0.48), h):
            if not ink[y, centre]:
                continue
            # Follow the contiguous central skin toward the cheek. A gap that separates
            # the drop from the cheek is a true matte boundary, not a colour guess.
            gaps = np.flatnonzero(~ink[y, :centre])
            if not gaps.size:
                continue
            end = int(gaps[-1])
            if end <= 0 or end > w * 0.43:
                continue
            mask[y, :end] = ink[y, :end]
        if mask.any():
            radius = max(1, round(0.014 * h))
            joined = cv2.dilate(
                mask.astype(np.uint8), np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
            )
            _, labels = cv2.connectedComponents(joined)
            mask &= labels == np.bincount(labels[mask]).argmax()
        y, x = np.nonzero(mask)
        if (
            len(y) < max(10, 0.0018 * h * w)
            or np.ptp(y) < 0.085 * h
            or np.ptp(x) > 0.31 * w
            or np.median(x) > 0.29 * w
            or y.max() < 0.70 * h
        ):
            continue
        # Keep soft outline pixels as well. The distance limits dilation before the skin
        # on narrow single-pixel gaps, so the movable drop never borrows the jaw outline.
        matte = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~(
            ink & ~mask
        )
        if side == "left":
            matte = matte[:, ::-1]
        isolated = np.zeros_like(face)
        isolated[top:bottom, left:right][matte] = base[top:bottom, left:right][matte]
        base[top:bottom, left:right][matte] = 0
        drops.append((side, isolated))
    if drops:
        # Tiny disconnected residues at the bottom of the pendant become false jaw
        # vertices in the head mesh. Return them to the same moving pendant, with AA.
        local = base[top:bottom, left:right]
        connected = cv2.dilate((local[..., 3] > 2).astype(np.uint8), np.ones((3, 3), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(connected)
        main = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
        for s, loose in drops:
            zone = loose[top:bottom, left:right]
            footprint = cv2.dilate((zone[..., 3] > 2).astype(np.uint8), np.ones((9, 9), np.uint8))
            parts = np.unique(labels[(footprint > 0) & (labels != main)])
            for k in parts:
                if 0 < k < count and stats[k, cv2.CC_STAT_AREA] < w * h * 0.012:
                    residue = (labels == k) & (local[..., 3] > 0)
                    zone[residue] = local[residue]
                    local[residue] = 0
    return base, drops


def _front_score(upper, lower, source):
    """Only visibly different, overlapping opaque paint supplies evidence of occlusion."""
    overlap = (upper[..., 3] > 210) & (lower[..., 3] > 210) & (source[..., 3] > 210)
    if overlap.sum() < 20:
        return 0
    a, b, target = (im[..., :3][overlap].astype(np.int16) for im in (upper, lower, source))
    distinctive = np.abs(a - b).max(axis=1) > 24
    first = np.abs(a - target).mean(axis=1)
    second = np.abs(b - target).mean(axis=1)
    wins = int((distinctive & (first + 10 < second)).sum())
    losses = int((distinctive & (second + 10 < first)).sum())
    # Weak evidence keeps the original material order instead of reversing two similar fabrics.
    return max(0, wins - 2 * losses) if wins > 24 else 0


def add_full_body(
    add, folder, limbs, size, center, source, *, sleeve_drapes=None, body_parent=None
):
    legs = _limb_pair(limbs, (1, 2), size, center)
    arms = (
        _limb_pair(sleeve_drapes, (1, 2), size, center)
        if sleeve_drapes
        else _limb_pair(limbs, (3, 4), size, center)
    )
    plates = []
    for suffix, side, plate in zip(("l", "r"), ("left", "right"), legs, strict=True):
        shaft, foot = split_ankle(plate)
        if foot is not None:
            plates.append(("foot_" + suffix, foot, "foot " + side, "Body/Feet"))
        plates.append(("leg_" + suffix, shaft, "leg " + side, "Body/Legs"))
    garment, shirt = (read_pass(folder, i, size) for i in (1, 2))
    ornaments = read_pass(folder, 3, size, semantic_tag="jewellery")
    drapes = read_pass(folder, 4, size, semantic_tag="sheer_fabric")
    shoulder_silks = []
    if sleeve_drapes:
        from .sleeve_drapes import remove_repeated_silk

        for i, suffix, side in ((3, "r", "right"), (4, "l", "left")):
            silk = read_pass(sleeve_drapes, i, size, semantic_tag="sheer_fabric")
            if silk[..., 3].any():
                for sheet in (drapes, garment):
                    remove_repeated_silk(sheet, silk)
                shoulder_silks.append(
                    (
                        f"sleeve_silk_{suffix}",
                        silk,
                        "top accessory ribbon " + side,
                        "Body/ShoulderSilk/SwingRibbon",
                    )
                )
    if not shirt[..., 3].any():
        raise ValueError("全身服装拆层中缺少躯干贴图")
    # A dangling ribbon may be behind both legs, between them, or cross the waist. Insert
    # it where its overlap with the original illustration supports that drawing order.
    if garment[..., 3].any():
        skirt_depth = split_skirt_depth(garment, legs, source)
        if skirt_depth:
            behind, garment = skirt_depth
            plates.insert(0, ("lower_garment_back", behind, "bottom skirt", "Body/Clothes/Rear"))
        plates.append(("lower_garment", garment, "bottom", "Body/Clothes"))
    foreground_arms = []
    sockets = []
    for suffix, side, plate in zip(("l", "r"), ("left", "right"), arms, strict=True):
        # An arm that crosses the chest keeps its original front depth. An isolated arm
        # has room for a real shoulder joint finished under the torso garment.
        _, top, _, bottom = Image.fromarray(plate).getbbox()
        distal = (plate[..., 3] > 128) & (shirt[..., 3] > 150)
        distal[: round(top + (bottom - top) * 0.27)] = False
        row = ("arm_" + suffix, plate, "arm " + side, "Body/Arms")
        if distal.sum() > 0.055 * np.count_nonzero(plate[..., 3] > 128):
            foreground_arms.append(row)
            continue
        socket = shoulder_socket(plate, shirt, center)
        if socket is not None and socket[..., 3].any():
            sockets.append(("shoulder_base_" + suffix, socket, "top " + side, "Body/Shoulders"))
        plates.append(row)
    plates[:0] = sockets
    plates.append(("shirt", shirt, "top", "Body/Clothes"))
    plates.extend(foreground_arms)
    fabrics = []
    depth_plan = Path(folder).parent / "art_refinements" / "garment.json"
    if depth_plan.is_file():
        from .garment_plates import install_garment_plates

        install_garment_plates(folder, size, plates, depth_plan)
        drape_parts = ()
    else:
        drape_parts = _detached_pieces(drapes)
    for piece in drape_parts:
        split = skirt_and_tails(piece)
        if split:
            fabrics.extend([(part, "ribbon") for part in split[:-1]])
            fabrics.append((split[-1], "skirt"))
        else:
            fabrics.append((piece, ""))
    for n, (item, kind) in enumerate(fabrics, 1):
        left, _, right, _ = Image.fromarray(item).getbbox()
        side = " left" if left >= center else " right" if right <= center else ""
        is_skirt = kind == "skirt" if kind else not side and right - left >= 0.30 * size[0]
        name, tag = ("skirt", "bottom skirt") if is_skirt else ("ribbon", "bottom ribbon")
        if is_skirt:
            separate_shared_hem(garment, item)
        for key, plate, _, _ in plates:
            if key == "lower_garment_back":
                separate_shared_hem(plate, item)
        scores = [
            _front_score(item, plate, source) - _front_score(plate, item, source)
            for _, plate, _, _ in plates
        ]
        differences = np.r_[0, np.cumsum(scores)]
        preferred = next((i for i, row in enumerate(plates) if row[0] == "shirt"), 2)
        pos = min(
            np.flatnonzero(differences == differences.max()), key=lambda i: abs(i - preferred)
        )
        if kind == "skirt":
            pos = max(
                pos,
                max((i + 1 for i, p in enumerate(plates) if p[0].startswith("ribbon_")), default=0),
            )
        group = "Body/Clothes/Skirt" if is_skirt else "Body/Clothes/SwingRibbon"
        plates.insert(int(pos), (f"{name}_{n}", item, tag + side, group))
    # Anchor an ornament whose centre sits on the lower garment to the
    # pelvis. Assigning it to topwear can put a rigid belt in body.bust.
    lower_y, lower_x = np.nonzero(garment[..., 3] > 128)
    waist = np.percentile(lower_y, 3) if lower_y.size else size[1]

    def ornament_tags(base):
        y, x = np.nonzero(base[..., 3] > 128)
        if (
            y.size
            and lower_x.size
            and np.median(y) >= waist
            and lower_x.min() <= np.median(x) <= lower_x.max()
        ):
            return "bottom rigid"
        return "top rigid"

    for n, item in enumerate(_detached_pieces(ornaments), 1):
        split = split_suspended_drop(item)
        if split is not None:
            base, drop = split
            plates.append(
                (f"costume_jewel_{n}", base, ornament_tags(base), "Body/Clothes/PinnedAccessory")
            )
            plates.append((f"tassel_{n}", drop, "top accessory", "Body/Clothes/SwingRibbon"))
        elif _hanging_ornament(item, Image.fromarray(item).getbbox()):
            plates.append((f"tassel_{n}", item, "top accessory", "Body/Clothes/SwingRibbon"))
        else:
            plates.append(
                (f"costume_jewel_{n}", item, ornament_tags(item), "Body/Clothes/PinnedAccessory")
            )
    for row in shoulder_silks:
        scores = [
            _front_score(row[1], other[1], source) - _front_score(other[1], row[1], source)
            for other in plates
        ]
        preferred = next(
            (i for i, part in enumerate(plates) if part[0] == "arm_" + row[0][-1]), len(plates)
        )
        votes = np.r_[0, np.cumsum(scores)]
        if preferred < len(plates):
            # A shoulder veil may cross the skirt and then pass behind the forearm.
            # Its long, patterned skirt overlap must never outvote the bare arm itself.
            silk, arm = row[1], plates[preferred][1]
            cut = (silk[..., 3] > 65) & (arm[..., 3] > 185)
            if cut.sum() > 40:
                sr, ar, target = (p[..., :3][cut].astype(np.int16) for p in (silk, arm, source))
                contrast = np.abs(sr - ar).max(axis=1) > 24
                benefit = np.abs(sr - target).mean(axis=1) - np.abs(ar - target).mean(axis=1)
                if contrast.sum() > 30 and np.median(benefit[contrast]) > 4:
                    votes = votes[: preferred + 1]
        position = min(np.flatnonzero(votes == votes.max()), key=lambda i: abs(i - preferred))
        plates.insert(int(position), row)
    if depth_plan.is_file():
        from .garment_plates import restore_approved_strokes

        restore_approved_strokes(depth_plan, plates, source)
    if body_parent is not None:
        from .garment_registration import register_clothing

        register_clothing(plates, body_parent, source)
    for name, plate, tags, group in plates:
        add(name, plate, tags, group)


def add_detailed_body(add, folder, size, center):
    def parts(n):
        return read_pass(folder, n, size)

    for index, name, tags in [
        (1, "lower_garment", "bottom"),
        (2, "shirt", "top"),
        (3, "sleeve", "arm"),
        (4, "outer_garment", "top"),
    ]:
        part = parts(index)
        if not np.any(part[..., 3]):
            continue
        if name == "sleeve":
            add_pair(add, name, part, tags, "Body/Arms", center)
        else:
            add(name, part, tags, "Body/Clothes")


def inset_crown(rear, crown):
    """Keep the underpaint inside the moving scalp where both draw the crown silhouette."""
    x, t, r, b = Image.fromarray(crown).getbbox()
    width, height = r - x, b - t
    yy, xx = np.indices(rear.shape[:2])
    alpha = crown[..., 3] > 100
    rows = np.flatnonzero(alpha.any(axis=1))
    if not rows.size:
        return rear
    left = alpha[rows].argmax(axis=1)
    right = alpha.shape[1] - 1 - alpha[rows, ::-1].argmax(axis=1)
    left = np.interp(yy[:, 0], rows, median_filter(left, size=5))[:, None]
    right = np.interp(yy[:, 0], rows, median_filter(right, size=5))[:, None]
    # Taper into the nape continuously. A hard cutoff at temple height exposes
    # two small horizontal ledges when rolls move the fringe away from the bob.
    phase = np.clip(((yy - t) / height - 0.28) / 0.55, 0, 1)
    smooth = phase**2 * (3 - 2 * phase)
    margin = width * (0.09 - 0.60 * smooth)
    upper = yy < t + 0.83 * height
    rear = rear.copy()
    rear[(yy < t + 0.15 * height) | (upper & ((xx < left + margin) | (xx > right - margin)))] = 0
    return rear


def retain_visible_paint(
    layers, out, original, plate, groups, *, decoration_masks=None, foreground=None, underpaint=None
):
    """Transfer the source brushwork onto the visible interiors of the registered split pieces.

    The isolated plate excludes features from unrelated body regions. Only the top piece owns
    a visible pixel; generated paint remains under overlaps for poses that reveal it.
    """
    height, width = original.shape[:2]
    covered = np.zeros((height, width), np.uint8)
    accessories = np.zeros_like(covered) if decoration_masks else None
    reach = max(4, round(min(width, height) * 0.018))
    protected = {}
    reference_agrees = np.abs(original[..., :3].astype(np.int16) - plate[..., :3]).max(axis=2) < 40
    use_original = reference_agrees & (original[..., 3] > 248)
    if foreground is not None and foreground.any():
        use_original &= cv2.dilate(foreground, np.ones((7, 7), np.uint8)) < 8
    paint = np.where(use_original[..., None], original[..., :3], plate[..., :3])
    for entry in reversed(layers):
        if entry.get("group") not in groups:
            continue
        path = out / entry["image"]["path"]
        with Image.open(path) as im:
            part = np.array(im.convert("RGBA"))
        rect = entry["rect"]
        x, y = int(rect["left"]), int(rect["top"])
        h, w = part.shape[:2]
        box = np.s_[y : y + h, x : x + w]
        local_plate = plate[box]
        # Compare local paint neighborhoods. A slight registration shift of an ink stroke
        # should retain the original ink; assignment across a different material should fade.
        a = cv2.GaussianBlur(part[..., :3], (0, 0), 2.5)
        b = cv2.GaussianBlur(local_plate[..., :3], (0, 0), 2.5)
        gap = np.abs(a.astype(np.int16) - b).max(axis=2)
        owned = (local_plate[..., 3] > 248) & (covered[box] < 8) & (part[..., 3] > 248)
        owned = cv2.erode(owned.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        # Keep the isolated underpaint around a foreground silhouette. The flattened
        # reference can include a cast shadow extending beyond its owner's alpha.
        # Include occluders just outside this crop when computing the clearance.
        blend = owned * np.clip((105.0 - gap) / 40.0, 0.0, 1.0)
        if underpaint is not None:
            blend *= underpaint[box] == 0
        guard = None
        if accessories is not None:
            x0, y0 = max(0, x - reach), max(0, y - reach)
            free = (accessories[y0 : y + h + reach, x0 : x + w + reach] < 8).astype(np.uint8)
            clearance = cv2.distanceTransform(free, cv2.DIST_L2, 5)[
                y - y0 : y - y0 + h, x - x0 : x - x0 + w
            ]
            safe = np.clip((clearance - 0.65 * reach) / (0.35 * reach), 0, 1)
            guard = (blend > 0) & (safe == 0)
            isolated = part[..., :3][guard].astype(np.int16)
            blend *= safe
        blend = blend[..., None]
        part[..., :3] = np.rint(part[..., :3] * (1 - blend) + paint[box] * blend)
        if guard is not None and guard.any():
            error = int(np.abs(part[..., :3][guard] - isolated).max())
            if error:
                raise ValueError(f"饰品下方的独立底画被回填覆盖：{entry['name']}")
            protected[entry["id"]] = {
                "visible_guard_pixels": int(guard.sum()),
                "max_rgb_error": error,
            }
        Image.fromarray(part).save(path)
        np.maximum(covered[box], part[..., 3], out=covered[box])
        footprint = (decoration_masks or {}).get(entry.get("id"))
        if footprint is not None:
            if footprint.shape != part.shape[:2]:
                raise ValueError(f"饰品选区与父层尺寸不符：{entry['name']}")
            np.maximum(accessories[box], np.minimum(footprint, part[..., 3]), out=accessories[box])
    return protected


def hair_in_front_of_clothes(rear, original, clothes, face_box):
    """Use observed occlusion to route an isolated length in front of the garment it covers."""
    height, width = rear.shape[:2]
    left, _, right, jaw = face_box
    opaque = rear[..., 3] > 64
    count, labels, stats, _ = cv2.connectedComponentsWithStats(opaque.astype("uint8"))
    hair = rear[..., :3].astype(np.int16)
    ref = original[..., :3].astype(np.int16)
    cloth = clothes[..., :3].astype(np.int16)
    hair_err = np.abs(ref - hair).max(axis=2)
    cloth_err = np.abs(ref - cloth).max(axis=2)
    distinctive = np.abs(hair - cloth).max(axis=2) > 24
    comparable = (
        (clothes[..., 3] > 240) & (original[..., 3] > 240) & (rear[..., 3] > 230) & distinctive
    )
    comparable[: max(0, jaw - 3)] = False
    promoted = np.zeros((height, width), np.uint8)
    for label in range(1, count):
        _, y, w, h, n = stats[label]
        if n < 60 or y + h <= jaw or w > (right - left) * 0.8:
            continue
        region = comparable & (labels == label)
        if region.sum() < max(40, n * 0.035):
            continue
        if ((hair_err[region] + 8) < cloth_err[region]).mean() > 0.72:
            promoted[labels == label] = 1
    if not promoted.any():
        return rear, np.zeros_like(rear)
    mask = cv2.dilate(promoted, np.ones((7, 7), np.uint8)).astype(bool)
    return np.where(mask[..., None], 0, rear), np.where(mask[..., None], rear, 0)


def locks_behind_shoulders(locks, original, clothes, face_box):
    """Classify a long lock by the visible owner where it meets the shoulder.

    A semantic pass may deliver two complete curls as 'side locks' even though the
    approved character shows sleeve or skin in front of them. Short temple locks whose
    only overlap is the face stay on the face side of the stack.
    """
    _, top, _, jaw = face_box
    color = locks[..., :3].astype(np.int16)
    cloth = clothes[..., :3].astype(np.int16)
    ref = original[..., :3].astype(np.int16)
    hair_error = np.abs(color - ref).max(axis=2)
    garment_error = np.abs(cloth - ref).max(axis=2)
    reliable = (
        (clothes[..., 3] > 210)
        & (original[..., 3] > 210)
        & (np.abs(cloth - color).max(axis=2) > 30)
    )
    reliable[:jaw] = False
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (locks[..., 3] > 96).astype(np.uint8)
    )
    owners = []
    for i in range(1, count):
        _, y, _, h, n = stats[i]
        if n < 50 or y + h < jaw + (jaw - top) * 0.25:
            continue
        region = reliable & (labels == i)
        if region.sum() < max(16, n * 0.0015):
            continue
        if np.mean(garment_error[region] + 8 < hair_error[region]) >= 0.72:
            owners.append(i)
    if not owners:
        return locks, np.zeros_like(locks)
    owned = cv2.dilate(np.isin(labels, owners).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(
        bool
    )
    return np.where(owned[..., None], 0, locks), np.where(owned[..., None], locks, 0)


def remove_repeated_locks(crown, locks):
    """Remove matched side-lock paint from the lower fringe while retaining a painted root."""
    base = crown.copy()
    a = locks[..., 3]
    count, labels, stats, _ = cv2.connectedComponentsWithStats((a > 60).astype(np.uint8))
    ref = cv2.GaussianBlur(crown[..., :3], (0, 0), 1.3).astype(float)
    lock = cv2.GaussianBlur(locks[..., :3], (0, 0), 1.3).astype(float)
    difference = np.abs(ref - lock).max(axis=2)
    for k in range(1, count):
        _, y, w, h, n = stats[k]
        if n < 50 or h < 16:
            continue
        region = (labels == k) & (crown[..., 3] > 150)
        lower = np.arange(a.shape[0])[:, None] > y + 0.52 * h
        samples = region & lower
        if samples.sum() < 0.10 * n or np.mean(difference[samples] < 45) < 0.58:
            continue
        radius = max(2, round(w * 0.045))
        mask = cv2.dilate(
            (labels == k).astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)),
        )
        q = np.clip((np.arange(a.shape[0])[:, None] - y - 0.32 * h) / max(1, 0.19 * h), 0, 1)
        # At the crown the underlying material continues. At the free tip only the independent lock remains.
        base[..., 3] = np.rint(base[..., 3] * (1 - mask * q)).astype(np.uint8)
        base[base[..., 3] == 0] = 0
    return base
