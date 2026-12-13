"""Separate differently coloured hanging fabrics attached to the same isolated garment plate."""

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, median_filter


def split_skirt_depth(garment, legs, reference):
    """Fit the front hem where the approved picture changes from cloth to visible leg skin."""
    bounds = Image.fromarray(garment).getbbox()
    if not bounds:
        return None
    l, t, r, b = bounds
    cloth = garment[t:b, l:r]
    leg = np.zeros_like(cloth)
    for limb in legs:
        source = limb[t:b, l:r]
        ink = source[..., 3] > leg[..., 3]
        leg[ink] = source[ink]
    ref = reference[t:b, l:r, :3].astype(np.int16)
    eligible = (leg[..., 3] > 195) & (cloth[..., 3] > 150)
    lerr = np.abs(ref - leg[..., :3]).max(axis=2)
    cerr = np.abs(ref - cloth[..., :3]).max(axis=2)
    front = eligible & (cerr + 12 < lerr) & (cerr < 48)
    rear = eligible & (lerr + 12 < cerr) & (lerr < 48)
    enough = max(40, eligible.sum() * 0.055)
    if min(front.sum(), rear.sum()) < enough:
        return None
    height, width = front.shape

    # Moving the hem down adds rear mistakes and removes front mistakes. Small
    # gaps between legs constrain the cut from neighbouring, observable columns.
    def seam(f, g, prior):
        cost = g.cumsum() - f.cumsum()
        tolerance = max(2, 0.004 * (f.sum() + g.sum()))
        good = np.flatnonzero(cost <= cost.min() + tolerance)
        return good[np.abs(good - prior).argmin()]

    center = seam(front.sum(axis=1), rear.sum(axis=1), 0.4 * height)
    if front[:center].sum() < 0.78 * front.sum() or rear[center:].sum() < 0.78 * rear.sum():
        return None
    anchors = []
    width_px = max(4, round(width * 0.025))
    for x in range(0, width, max(2, width_px // 3)):
        window = slice(max(0, x - width_px), min(width, x + width_px + 1))
        f, g = front[:, window].sum(axis=1), rear[:, window].sum(axis=1)
        if min(f.sum(), g.sum()) < max(12, width_px * 0.5):
            continue
        y = seam(f, g, center)
        if abs(y - center) < height * 0.19:
            anchors.append((x, y))
    if len(anchors) < 3:
        return None
    xs, ys = np.array(anchors).T
    boundary = np.interp(np.arange(width), xs, median_filter(ys, size=3))
    is_front = np.arange(height)[:, None] <= boundary[None, :]
    if (front & ~is_front).sum() > front.sum() * 0.20:
        return None
    back, apron = garment.copy(), np.zeros_like(garment)
    apron[t:b, l:r][is_front] = cloth[is_front]
    back[t:b, l:r][is_front] = 0
    return back, apron


def skirt_and_tails(plate):
    box = Image.fromarray(plate).getbbox()
    if not box:
        return []
    l, t, r, b = box
    crop = plate[t:b, l:r]
    h, w = crop.shape[:2]
    if min(w, h) < 30:
        return []
    factor = min(1, 550 / max(w, h))
    work = cv2.resize(crop, (round(w * factor), round(h * factor)), interpolation=cv2.INTER_AREA)
    height, width = work.shape[:2]
    yy, xx = np.indices((height, width))
    opaque = work[..., 3] > 100
    top = opaque & (yy < height * 0.27)
    end = opaque & (yy > height * 0.72)
    sides = [xx < width * 0.5, xx >= width * 0.5]
    if top.sum() < 30 or any((end & side).sum() < 20 for side in sides):
        return []
    # A connected skirt can have two same-material pleats. Require a visible material
    # change and negative space between the two free tips before proposing a split.
    if np.count_nonzero(end & (np.abs(xx / width - 0.5) < 0.12)) > 0.065 * end.sum():
        return []
    lab = cv2.cvtColor(work[..., :3], cv2.COLOR_RGB2LAB)
    upper_color = np.median(lab[top], axis=0)
    if any(np.linalg.norm(np.median(lab[end & side], axis=0) - upper_color) < 30 for side in sides):
        return []
    mask = np.full(opaque.shape, cv2.GC_BGD, np.uint8)
    mask[opaque] = cv2.GC_PR_BGD
    mask[opaque & (yy > height * 0.52)] = cv2.GC_PR_FGD
    mask[top] = cv2.GC_BGD
    mask[end] = cv2.GC_FGD
    cv2.grabCut(
        work[..., :3].copy(),
        mask,
        None,
        np.zeros((1, 65)),
        np.zeros((1, 65)),
        4,
        cv2.GC_INIT_WITH_MASK,
    )
    textile = (mask & 1) > 0
    pieces = []
    skirt = plate.copy()
    for side in sides:
        region = textile & side
        _, groups = cv2.connectedComponents(
            cv2.dilate(region.astype(np.uint8), np.ones((3, 3), np.uint8))
        )
        if not (region & end).any():
            return []
        group = np.bincount(groups[region & end]).argmax()
        region &= groups == group
        # A metallic trim may run continuously from a skirt onto a scarf. Detect the
        # first broad band of the scarf's own material per column, so the upper skirt's
        # thin piping stays with the skirt instead of swinging from the scarf hinge.
        lower_color = np.median(lab[end & side], axis=0)
        chroma = np.linalg.norm(lab[..., 1:] - lower_color[1:], axis=2)
        delta = np.linalg.norm(lab - lower_color, axis=2)
        core = (
            region
            & (chroma < max(12, np.percentile(chroma[end & side], 57)))
            & (delta < max(24, np.linalg.norm(lower_color - upper_color) * 0.69))
        )
        _, cores = cv2.connectedComponents(
            cv2.dilate(core.astype(np.uint8), np.ones((5, 5), np.uint8))
        )
        if not (core & end).any():
            return []
        focus = np.bincount(cores[core & end]).argmax()
        core &= cores == focus
        columns = np.flatnonzero(core.sum(axis=0) >= max(3, height * 0.014))
        if len(columns) < width * 0.025:
            return []
        first_y = median_filter(core[:, columns].argmax(axis=0), size=5)
        start = np.interp(np.arange(width), columns, first_y)
        pad = max(3, width * 0.042)
        region = (
            opaque
            & side
            & (xx > columns.min() - pad)
            & (xx < columns.max() + pad)
            & (yy >= start[None, :] - 1)
        )
        y, x = np.nonzero(region)
        if y.min() < 0.21 * height or y.min() > 0.70 * height or np.ptp(x) >= 0.50 * width:
            return []
        owned = cv2.resize(region.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(
            bool
        )
        # Associate the anti-aliased outer hem with the same fabric as its opaque neighbour.
        outer = (crop[..., 3] > 0) & (crop[..., 3] < 120)
        owned |= outer & cv2.dilate(owned.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        strip = np.zeros_like(plate)
        strip[t:b, l:r][owned] = crop[owned]
        skirt[t:b, l:r][owned] = 0
        pieces.append(strip)
    # Hairline fragments of the copper hem must move with their parent tail. They can
    # otherwise stretch the skirt mesh all the way down to the tip of a detached scarf.
    body = skirt[t:b, l:r]
    radius = max(1, round(min(w, h) * 0.006))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    thick = cv2.erode((body[..., 3] > 40).astype(np.uint8), kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(thick)
    keep = [
        i for i in range(1, n) if stats[i, 1] < h * 0.28 and stats[i, 4] > max(20, w * h * 0.003)
    ]
    if keep:
        main = np.isin(labels, keep).astype(np.uint8)
        reach = cv2.distanceTransform(1 - main, cv2.DIST_L2, 5)
        residual = (body[..., 3] > 0) & (reach > radius * 3 + 2)
        yy, xx = np.indices((h, w))
        residual &= yy > h * 0.28
        for s, piece in enumerate(pieces):
            assign = residual & ((xx < w * 0.5) if s == 0 else (xx >= w * 0.5))
            piece[t:b, l:r][assign] = body[assign]
            body[assign] = 0
    # Reconstruct each hidden root from the fabric just below the skirt. The extension
    # stays entirely behind fully opaque skirt pixels in the neutral stacking order.
    skirt_mask = skirt[t:b, l:r, 3] >= 252
    for strip in pieces:
        piece = strip[t:b, l:r]
        hit = piece[..., 3] > 128
        rows, cols = np.nonzero(hit)
        extent = np.ptp(rows) + 1
        seam = rows.min()
        row = min(rows.max(), seam + max(2, round(extent * 0.13)))
        xs = np.flatnonzero(hit[row])
        if xs.size < 3:
            continue
        hip_columns = np.nonzero(skirt_mask[: max(2, round(h * 0.17))])[1]
        if not hip_columns.size:
            continue
        hip = np.quantile(hip_columns, 0.14 if np.median(cols) < w / 2 else 0.86)
        root_y = min(seam - 1, round(h * 0.14))
        span = max(2, xs[-1] - xs[0] + 1)
        for y in range(root_y, row + 1):
            u = (y - root_y) / max(1, row - root_y)
            mid = hip + (xs.mean() - hip) * u
            width_at_y = span * (0.42 + 0.58 * u)
            x = np.arange(
                max(0, round(mid - width_at_y / 2)), min(w, round(mid + width_at_y / 2) + 1)
            )
            x = x[skirt_mask[y, x] & (piece[y, x, 3] == 0)]
            src = np.clip(
                np.rint((x - mid) * span / width_at_y + xs.mean()).astype(int), xs[0], xs[-1]
            )
            piece[y, x] = piece[row, src]
    return [*pieces, skirt]


def separate_shared_hem(back, top):
    """Inset a hidden backing where two generated clothing plates share the same outside seam."""
    box = Image.fromarray(back).getbbox()
    if not box:
        return
    l, t, r, b = box
    base, upper = back[t:b, l:r], top[t:b, l:r]
    ba, ta = base[..., 3], upper[..., 3]
    reach = max(5, round(min(r - l, b - t) * 0.035))

    def inward(alpha):
        padded = np.pad((alpha > 96).astype(np.uint8), 1)
        return cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]

    db, dt = inward(ba), inward(ta)
    matches = np.abs(base[..., :3].astype(np.int16) - upper[..., :3]).max(2) < 30
    shared = (ta > 100) & (ba > 96) & (db <= 2.2) & (dt <= 3.8) & matches
    if shared.sum() < max(8, 0.025 * min(r - l, b - t)):
        return
    near = cv2.distanceTransform((~shared).astype(np.uint8), cv2.DIST_L2, 5)
    area = (near < reach) & (ta >= 190) & (ba > 0) & (db < reach)
    if not area.any():
        return
    donors = (db >= reach) & (ba > 210)
    if donors.any():
        indices = distance_transform_edt(~donors, return_distances=False, return_indices=True)
        base[area, :3] = base[tuple(indices[:, area])][:, :3]
    # Assign the common sampled outline to its outer garment while keeping the antialiasing.
    uf, bf = ta[area].astype(float) / 255, ba[area].astype(float) / 255
    ta[area] = np.rint(255 * (uf + bf * (1 - uf)))
    base[area] = 0
