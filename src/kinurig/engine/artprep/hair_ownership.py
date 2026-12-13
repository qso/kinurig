"""Resolve duplicate paint on registered hair plates without changing their drawing grid."""

from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from ..qa.duplicate_paint import audit_duplicate_paint
from ..qa.split_fidelity import compare_paint


def _flood(start, within, goal):
    distance = np.where(start, 0, 32760).astype(np.int16)
    for step in range(1, min(32760, 1 + sum(distance.shape))):
        near = cv2.erode(distance, np.ones((3, 3), np.uint8)) + 1
        added = (distance > near) & within
        if not added.any():
            break
        distance[added] = step
        if distance[goal].min() + 5 <= step:
            break
    return distance


def _connect(a, source):
    # Reconnect only inside the original paint, along a shortest path between
    # surviving pieces. A bridge can never jump a gap in the original alpha.
    region = source[..., 3] > 64
    for _ in range(24):
        n, lab, stats, _ = cv2.connectedComponentsWithStats(np.uint8(a[..., 3] > 64))
        if n <= 1:
            raise ValueError("原发缕被完全覆盖，需要复核归属")
        core = lab == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
        rest = (lab != 0) & ~core
        if rest.sum() < 40:
            break
        forward = _flood(core, region, rest)
        limit = int(forward[rest].min())
        if limit == 32760:
            break
        reverse = _flood(rest, region, core)
        bridge = (forward.astype(int) + reverse <= limit + 3) & region & (a[..., 3] == 0)
        if not bridge.any():
            break
        a[bridge] = source[bridge]
    if rest.sum() >= 55:
        raise ValueError("后发去重后存在不连通的发缕，请重画交叉处")
    a[cv2.dilate(core.astype("uint8"), np.ones((7, 7), np.uint8)) == 0] = 0


def _resolve(arts, flow, bounds, suspects, *, parents_only):
    x, y, w, h = bounds
    original = {k: a.copy() for k, a in arts.items()}
    for k, u in combinations(arts, 2):
        a, b = arts[k], arts[u]
        parent = flow[k]["role"] == "mantle"
        if (parents_only and not parent) or (parent and flow[u]["parent"] == k):
            continue  # Preserve the intentional underlap directly beneath a cut.
        if flow[u]["role"] == "mantle":
            if parent:
                # Preserve the scalp on the deepest plate. The outer wave owns
                # its tips. Only touch sheet-to-sheet overlap near measured hits.
                ys = np.where(a[..., 3] > 80)[0]
                crown = np.arange(h)[:, None] < ys.min() + np.ptp(ys) * 0.24
                targets = [(b, a, crown), (a, b, ~crown)]
            else:
                targets = [(b, a, True)]
        else:
            targets = [(a, b, True)]
        for donor, owner, mask in targets:
            ink = donor[..., 3] > 0
            both = (owner[..., 3] == 255) & ink & mask
            if both.sum() < 60:
                continue
            anchor = (donor[..., 3] > 160) & (owner[..., 3] < 64)
            if not anchor.any():
                continue
            trim = both & (distance_transform_edt(~anchor) > max(3, round(h * 0.011)))
            if parent:
                zone = np.zeros((h, w), bool)
                for pair in suspects:
                    if (pair["lower"], pair["upper"]) != (k, u):
                        continue
                    for x1, y1, x2, y2 in pair["regions_xyxy"]:
                        zone[max(0, y1 - y) : y2 - y, max(0, x1 - x) : x2 - x] = True
                if not zone.any():
                    continue
                trim &= distance_transform_edt(~zone) <= max(5, round(h * 0.030))
                if owner is a:
                    trim &= distance_transform_edt(ink) < max(4, round(h * 0.019))
            if owner is a and trim.any():
                # When a cut sits below another sheet, transfer its visible ink
                # before removing the copy. The composite stays the same at rest.
                a[trim] = np.asarray(Image.alpha_composite(Image.fromarray(a), Image.fromarray(b)))[
                    trim
                ]
            donor[trim] = 0
    for key, a in arts.items():
        _connect(a, original[key])


def resolve_ownership(layout, rows, guide):
    flow = guide["layers"]
    bounds = guide["plan"]["region"]
    x, y, w, h = bounds
    assets = {r["id"]: r for r in rows if r.get("id") in flow}
    arts = {}
    windows = {}
    for key, row in assets.items():
        r = row["rect"]
        l, t = round(r["left"]) - x, round(r["top"]) - y
        window = np.s_[t : t + round(r["height"]), l : l + round(r["width"])]
        windows[key] = window
        arts[key] = np.zeros((h, w, 4), np.uint8)
        with Image.open(layout.parent / row["image"]["path"]) as im:
            arts[key][window] = np.asarray(im.convert("RGBA"))

    def stack():
        net = Image.new("RGBA", (w, h))
        for a in arts.values():
            net.alpha_composite(Image.fromarray(a))
        return net

    def shared():
        return [
            p
            for p in audit_duplicate_paint(layout)["suspects"]
            if p["lower"] in flow and p["upper"] in flow and p["evidence"] == "shared_silhouette"
        ]

    before = stack()
    hits = shared()
    history = []
    for step in range(3):
        if not hits:
            break
        history.append(hits)
        _resolve(arts, flow, bounds, hits, parents_only=step > 0)
        for key, a in arts.items():
            Image.fromarray(a[windows[key]]).save(layout.parent / assets[key]["image"]["path"])
        hits = shared()
    delta = compare_paint(before, stack())
    if hits or delta["pixels_over_20"] > max(8, round(w * h * 0.0002)):
        raise ValueError("后发仍有相同轮廓或可见画面发生变化，需检查发缕的绘制顺序")
    over = np.zeros((h, w), bool)
    for k in reversed(arts):
        a = arts[k][..., 3]
        flow[k]["exposed_in_group"] = int(((a > 64) & ~over).sum())
        if flow[k]["parent"] != k:
            if not flow[k]["exposed_in_group"]:
                raise ValueError(f"{k} 在后发组内完全被遮挡，请检查发缕顺序和轮廓")
            parent = arts[flow[k]["parent"]][..., 3]
            flow[k]["underlap_pixels"] = int(((a == 255) & (parent == 255)).sum())
        over |= a >= 245
    guide["ownership"] = {"rounds": history, "remaining": hits, "restack": delta}
