"""Find repeated, registered silhouettes on separate movable clothing, accessory and hair layers."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..models.schemas import LayoutManifest
from ..packaging.psd_builder import visible_in_neutral_pose


@dataclass
class _Plate:
    name: str
    role: str
    group: str
    x: int
    y: int
    rgba: Image.Image

    def local(self, box):
        l, t, r, b = box
        return np.asarray(self.rgba.crop((l - self.x, t - self.y, r - self.x, b - self.y)))


def _signature(rgba):
    # Include both coverage and visible colour. The same flat pink fill alone is weak evidence.
    coverage = rgba[..., 3:4].astype(np.float32) / 255
    rgb = rgba[..., :3] * coverage + 128 * (1 - coverage)
    return np.concatenate([rgb.astype(np.uint8), rgba[..., 3:4]], axis=2)


def _find_pair(a, b, scale):
    size, step, search = 25, 8, 4
    left, top = max(a.x, b.x), max(a.y, b.y)
    right = min(a.x + a.rgba.width, b.x + b.rgba.width)
    bottom = min(a.y + a.rgba.height, b.y + b.rgba.height)
    if right - left < 9 or bottom - top < 9:
        return []
    l, t = left - size // 2, top - size // 2
    box = l, t, right + size // 2 + search, bottom + size // 2 + search
    aa, bb = a.local(box), b.local(box)
    fa, fb = _signature(aa), _signature(bb)
    ink_a, ink_b = aa[..., 3] > 128, bb[..., 3] > 128
    # Scan where both silhouettes occupy a patch. Test distinctive corners only.
    boundary = cv2.morphologyEx(
        ink_a.astype(np.uint8),
        cv2.MORPH_GRADIENT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
    )
    corners = cv2.goodFeaturesToTrack(
        cv2.cvtColor(fa[..., :3], cv2.COLOR_RGB2GRAY),
        maxCorners=0,
        qualityLevel=0.022,
        minDistance=3,
        mask=boundary,
        blockSize=3,
    )
    if corners is None:
        return []
    feature_map = np.zeros(ink_a.shape, np.uint8)
    for x, y in np.rint(corners[:, 0]).astype(int):
        feature_map[
            np.clip(y, 0, feature_map.shape[0] - 1), np.clip(x, 0, feature_map.shape[1] - 1)
        ] = 1
    hits = np.zeros(ink_a.shape, np.uint8)
    for y in range(search, ink_a.shape[0] - size - search + 1, step):
        for x in range(search, ink_a.shape[1] - size - search + 1, step):
            crop = np.s_[y : y + size, x : x + size]
            fg = ink_a[crop]
            if not 65 <= fg.sum() <= size * size - 45 or feature_map[crop].sum() < 3:
                continue
            around = np.s_[y - search : y + size + search, x - search : x + size + search]
            if ink_b[around].sum() < 55:
                continue
            field = cv2.matchTemplate(fb[around], fa[crop], cv2.TM_CCOEFF_NORMED)
            _, similarity, _, (dx, dy) = cv2.minMaxLoc(field)
            if similarity < 0.94:
                continue
            sy, sx = y + dy - search, x + dx - search
            other = bb[sy : sy + size, sx : sx + size]
            bg = other[..., 3] > 128
            both = fg & bg
            if both.sum() < 65 or both.sum() / (fg | bg).sum() < 0.86:
                continue
            paint = aa[crop][..., :3][both].astype(int)
            delta = np.abs(paint - other[..., :3][both]).max(axis=1)
            if (
                np.mean(delta <= 28) < 0.80
                or np.max(np.ptp(np.percentile(paint, [10, 90], axis=0), axis=0)) < 26
            ):
                continue
            hits[crop] = 1
    count, _, stats, _ = cv2.connectedComponentsWithStats(hits)
    regions = []
    for i in range(1, count):
        x, y, w, h, area = map(int, stats[i])
        if area < size * (size + step):
            continue
        regions.append(
            [
                round((l + x) / scale),
                round((t + y) / scale),
                round((l + x + w) / scale),
                round((t + y + h) / scale),
            ]
        )
    return regions


def _painted_under_accessory(lower, upper, scale):
    """A small cut-out can also have a fully opaque copy painted into its backing."""
    if upper.role != "headwear" and upper.group.rsplit("/", 1)[-1] not in {
        "PinnedAccessory",
        "SewnDetail",
        "DrapedCord",
        "SwingRibbon",
    }:
        return None
    w, h = upper.rgba.size
    box = (upper.x, upper.y, upper.x + w, upper.y + h)
    if (
        box[2] <= lower.x
        or box[3] <= lower.y
        or box[0] >= lower.x + lower.rgba.width
        or box[1] >= lower.y + lower.rgba.height
    ):
        return None
    # Compare distinctive paint and ink edges, not blank cloth or a single flat colour.
    item = np.asarray(upper.rgba)
    core = item[..., 3] > 195
    if (
        core.sum() < 24
        or max(np.ptp(np.percentile(item[..., :3][core], [10, 90], axis=0), axis=0)) < 35
    ):
        return None
    gray = cv2.cvtColor(_signature(item)[..., :3], cv2.COLOR_RGB2GRAY)
    edges = (cv2.Canny(gray, 32, 85) > 0) & cv2.dilate(
        core.astype(np.uint8), np.ones((3, 3), np.uint8)
    ).astype(bool)
    if edges.sum() < 12:
        return None
    pad = 4
    under = lower.local((box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad))
    ugray = cv2.cvtColor(_signature(under)[..., :3], cv2.COLOR_RGB2GRAY)
    ink = cv2.dilate(cv2.Canny(ugray, 32, 85), np.ones((3, 3), np.uint8)) > 0
    target = item[..., :3][core].astype(np.int16)
    for dy in range(2 * pad + 1):
        for dx in range(2 * pad + 1):
            other = under[dy : dy + h, dx : dx + w]
            valid = other[..., 3][core] > 180
            if valid.mean() < 0.8:
                continue
            error = np.abs(other[..., :3][core] - target).max(axis=1)
            colour_match = ((error <= 24) & valid).mean()
            edge_match = ink[dy : dy + h, dx : dx + w][edges].mean()
            if colour_match >= 0.83 and edge_match >= 0.73:
                return [round(v / scale) for v in box]
    return None


def audit_duplicate_paint(manifest_path: Path):
    layout = LayoutManifest.model_validate_json(manifest_path.read_bytes())
    scale = min(1.0, 1152 / max(layout.canvas.width, layout.canvas.height))
    groups = {g.path: g for g in layout.groups}
    plates = []
    supported = ("arm", "sleeve", "bottom", "top", "headwear", "accessory", "hair", "leg")
    for entry in layout.layers:
        role = next((r for r in supported if r in entry.tags), None)
        if (
            not role
            or entry.reference
            or not entry.visible
            or entry.opacity <= 0.5
            or not visible_in_neutral_pose(entry)
        ):
            continue
        chain = (entry.group or "").split("/")
        if any(
            not g.visible or g.opacity <= 0.5
            for i in range(1, len(chain) + 1)
            if (g := groups.get("/".join(chain[:i])))
        ):
            continue
        rect = entry.rect
        x, y = round(rect.left * scale), round(rect.top * scale)
        width = max(1, round(rect.width * scale))
        height = max(1, round(rect.height * scale))
        if min(width, height) < 8:
            continue
        # Crop to the canvas before allocating the resized image (imported layers may extend off it).
        l = max(x, 0)
        t = max(y, 0)
        r = min(x + width, round(layout.canvas.width * scale))
        b = min(y + height, round(layout.canvas.height * scale))
        if r <= l or b <= t:
            continue
        with Image.open(manifest_path.parent / entry.image.path) as src:
            im = src.convert("RGBA")
            box = (
                (l - x) * im.width / width,
                (t - y) * im.height / height,
                (r - x) * im.width / width,
                (b - y) * im.height / height,
            )
            im = im.resize((r - l, b - t), Image.Resampling.LANCZOS, box=box)
        plates.append(_Plate(entry.id or entry.name, role, entry.group or "", l, t, im))
    suspects = []
    overlaps = 0
    for i, lower in enumerate(plates):
        for upper in plates[i + 1 :]:
            if (
                min(lower.x + lower.rgba.width, upper.x + upper.rgba.width) - max(lower.x, upper.x)
                < 8
                or min(lower.y + lower.rgba.height, upper.y + upper.rgba.height)
                - max(lower.y, upper.y)
                < 8
            ):
                continue
            overlaps += 1
            boxes = _find_pair(lower, upper, scale)
            reason = "shared_silhouette"
            if not boxes:
                match = _painted_under_accessory(lower, upper, scale)
                if match:
                    boxes = [match]
                    reason = "accessory_painted_on_backing"
            if boxes:
                suspects.append(
                    {
                        "lower": lower.name,
                        "upper": upper.name,
                        "regions_xyxy": boxes,
                        "evidence": reason,
                    }
                )
    return {
        "status": "review" if suspects else "pass" if overlaps else "not_measured",
        "eligible_layers": len(plates),
        "overlapping_pairs_checked": overlaps,
        "suspects": suspects,
        "method": "Overlapping clothing, hair and accessory silhouettes. Registered 25 px patches at up to 1152 px canvas height/width, ±4 px registration tolerance, matching corners, coverage and pigment. Opaque backings also checked against the pigment and ink edges of registered movable accessories. Boxes in original canvas pixels. A match needs an ownership review.",
    }
