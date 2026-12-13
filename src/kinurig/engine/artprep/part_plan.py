"""Propose movable parts and register artist selections to each plate's native resolution."""

import json
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

FORMAT = "live2d-part-plan"


def _coordinates(cut, scales, origin=(0, 0)):
    result = dict(cut)
    for key in ("polygon", "cheek_edge", "seam"):
        if key in cut:
            points = np.asarray(cut[key], dtype=float)
            if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
                raise ValueError(f"Invalid {key} points")
            result[key] = ((points - origin) * scales).tolist()
    if "contours" in cut:
        result["contours"] = [
            _coordinates({"polygon": ring}, scales, origin)["polygon"] for ring in cut["contours"]
        ]
    if "ellipse" in cut:
        ellipse = np.asarray(cut["ellipse"], dtype=float)
        if ellipse.shape != (4,) or not np.isfinite(ellipse).all() or min(ellipse[2:]) <= 0:
            raise ValueError("Invalid ellipse")
        ellipse[:2] -= origin
        result["ellipse"] = (ellipse * np.tile(scales, 2)).tolist()
    if "cloth_slope" in cut:
        result["cloth_slope"] = cut["cloth_slope"] * scales[0] / scales[1]
    return result


def convert_spec(spec, scales, origin=(0, 0)):
    result = {"cuts": [_coordinates(cut, scales, origin) for cut in spec["cuts"]]}
    if "shared_cloth" in spec:
        shared = spec["shared_cloth"]
        result["shared_cloth"] = {
            **_coordinates(shared, scales, origin),
            "margin": shared["margin"] * min(scales),
            "seam_half_width": shared["seam_half_width"] * scales[0],
            "crossings": [_coordinates(item, scales, origin) for item in shared["crossings"]],
        }
    return result


def portable_plan(specs):
    parents = {}
    for key, spec in specs.items():
        size = np.asarray(spec["size"])
        parents[key] = convert_spec(spec, 1 / size)
        if "shared_cloth" in spec:
            parents[key]["shared_cloth"]["margin"] = spec["shared_cloth"]["margin"] / min(size)
    return {"format": FORMAT, "version": 1, "coordinates": "parent-normalized", "parents": parents}


def read_portable_plan(path):
    path = Path(path)
    plan = json.loads(path.read_text())
    if not isinstance(plan, dict):
        raise ValueError("细拆配方应为 JSON 对象")  # noqa: TRY004
    if "format" not in plan:
        if not plan or not all(
            isinstance(v, dict)
            and isinstance(v.get("cuts"), list)
            and isinstance(v.get("size"), list)
            and len(v["size"]) == 2
            for v in plan.values()
        ):
            raise ValueError("缺少细拆配方格式和父层信息")
        return plan
    if (
        (plan.get("format"), plan.get("version")) != (FORMAT, 1)
        or plan.get("coordinates") not in ("parent-normalized", "canvas-normalized")
        or not isinstance(plan.get("parents"), dict)
    ):
        raise ValueError("不支持的细拆配方格式或坐标系")
    identifiers = set()
    for parent, spec in plan["parents"].items():
        if not isinstance(spec, dict) or not isinstance(spec.get("cuts"), list):
            raise ValueError(f"父层 {parent} 缺少 cuts")  # noqa: TRY004
        for cut in spec["cuts"]:
            key = cut.get("id", "") if isinstance(cut, dict) else ""
            if (
                not re.fullmatch(r"[a-zA-Z0-9_]{1,96}", key)
                or key in identifiers
                or not isinstance(cut.get("group"), str)
                or not cut["group"].strip()
            ):
                raise ValueError(f"父层 {parent} 的切片 ID 或分组无效")
            identifiers.add(key)
            shapes = set(cut) & {"mask", "ellipse", "polygon", "contours", "cheek_edge"}
            if len(shapes) != 1:
                raise ValueError(f"{key} 须有一个几何选区或一张蒙版")
    for spec in plan["parents"].values():
        for cut in spec.get("cuts", []):
            raster = cut.pop("mask", None)
            if raster is None:
                continue
            file = (path.parent / raster).resolve()
            if not file.is_relative_to(path.parent.resolve()):
                raise ValueError("选区蒙版须位于配方目录内")
            with Image.open(file) as im:
                if im.width * im.height > 16_000_000:
                    raise ValueError("选区超过 16 MP")
                channel = im.getchannel("A") if "A" in im.getbands() else im.convert("L")
                binary = (np.asarray(channel) > 127).astype(np.uint8)
            contours = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
            cut["contours"] = [
                (ring[:, 0] / [binary.shape[1], binary.shape[0]]).tolist()
                for ring in contours
                if len(ring) >= 3
            ]
            if not cut["contours"]:
                raise ValueError("选区蒙版为空")
    for spec in plan["parents"].values():
        convert_spec(spec, [1.0, 1.0])
        for cut in spec["cuts"]:
            for key in ("polygon", "cheek_edge"):
                if key in cut and len(cut[key]) < (2 if key == "cheek_edge" else 3):
                    raise ValueError("选区顶点不足")
            polygons = cut.get("contours", [])
            if "contours" in cut and (not polygons or any(len(r) < 3 for r in polygons)):
                raise ValueError("轮廓为空")
            if "cheek_edge" in cut and (
                cut.get("image_side") not in ("left", "right")
                or not np.all(np.diff(np.asarray(cut["cheek_edge"])[:, 1]) > 0)
            ):
                raise ValueError("耳侧轮廓须注明画面侧并自上向下")
    return plan


def copy_plan(source, target):
    data = read_portable_plan(source)
    if "format" not in data:
        data = portable_plan(data)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def load_plan(path, layers, canvas=None):
    plan = read_portable_plan(path)
    sizes = {e.get("id"): [e["image"]["width"], e["image"]["height"]] for e in layers}
    # Keep explicit native recipes from projects predating normalized plans.
    if "format" not in plan:
        return plan
    specs = {}
    rects = {e.get("id"): e["rect"] for e in layers if "rect" in e}
    for key, spec in plan["parents"].items():
        if key not in sizes:
            raise ValueError(f"配方的父层不存在：{key}")
        size = sizes[key]
        if plan["coordinates"] == "canvas-normalized":
            if not canvas or key not in rects:
                raise ValueError("整图选区需要画布尺寸和父层位置")
            rect = rects[key]
            frame = np.array([canvas["width"], canvas["height"]], dtype=float)
            origin = np.array([rect["left"], rect["top"]]) / frame
            scales = frame * size / [rect["width"], rect["height"]]
            specs[key] = {"size": size, **convert_spec(spec, scales, origin)}
        else:
            specs[key] = {"size": size, **convert_spec(spec, size)}
    return specs


def _hair_tips(alpha, rear):
    h, w = alpha.shape
    filled = alpha > 72
    if min(w, h) < 18 or not filled.any():
        return []
    bottom = h - np.argmax(filled[::-1], axis=0)
    bottom[~filled.any(axis=0)] = 0
    profile = median_filter(bottom, size=max(3, w // 80 * 2 + 1)).astype(float)
    pad = np.r_[0, profile, 0]
    peaks, props = find_peaks(pad, prominence=max(4, 0.055 * h), distance=max(5, w // 9))
    peaks -= 1
    candidates = sorted(zip(peaks, props["prominences"]), key=lambda item: -item[1])
    chosen = []
    for peak, prominence in candidates:
        tip = profile[peak]
        if tip < 0.42 * h:
            continue
        # Follow each terminal lobe back up to where it joins its neighbours.
        depth = min(prominence * 0.88, h * (0.39 if rear else 0.28))
        if depth < max(4, 0.045 * h):
            continue
        root = tip - depth
        left = right = int(peak)
        while left > 0 and profile[left - 1] > root:
            left -= 1
        while right < w - 1 and profile[right + 1] > root:
            right += 1
        width = right - left + 1
        if (
            width < max(4, 0.026 * w)
            or width > w * 0.55
            or any(left <= hi and lo <= right for lo, hi, _ in chosen)
        ):
            continue
        height = depth + min(depth * 0.28, 0.06 * h)
        top = tip - height
        cut = {
            "group": "SwingRear" if rear else "SwingFringe",
            "silhouette": True,
            "polygon": [
                [left, root],
                [left + 0.34 * width, top],
                [right - 0.24 * width, top + depth * 0.06],
                [right, root],
                [right + 1, h],
                [left - 1, h],
            ],
        }
        chosen.append((left, right, cut))
        if len(chosen) >= (4 if rear else 5):
            break
    return [
        dict(cut, id=("rear_strand_" if rear else "bang_") + str(i))
        for i, (_, _, cut) in enumerate(sorted(chosen), 1)
    ]


def _ears(alpha, eye_y):
    h, w = alpha.shape
    if min(h, w) < 24 or not 0 < eye_y < h:
        return []
    skin = alpha > 96
    valid = np.flatnonzero(skin.any(axis=1))
    if len(valid) < 8:
        return []
    cuts = []
    for side, face in (("left", skin), ("right", skin[:, ::-1])):
        edge = median_filter(np.interp(np.arange(h), valid, face[valid].argmax(axis=1)), size=5)
        # Ears form a local outward bulge between the temple and jaw at eye level.
        start = max(valid[0], round(eye_y - 0.19 * h))
        stop = min(valid[-1], round(eye_y + 0.27 * h))
        if stop - start < 10:
            continue
        rows = np.arange(start, stop + 1)
        cheek = np.interp(rows, [start, stop], [edge[start], edge[stop]])
        outside = cheek - edge[rows]
        k = int(outside.argmax())
        if not 0.028 * w <= outside[k] <= 0.23 * w or not start + 2 < rows[k] < stop - 2:
            continue
        lo = hi = k
        while lo > 0 and outside[lo - 1] > max(0.012 * w, outside[k] * 0.25):
            lo -= 1
        while hi + 1 < len(rows) and outside[hi + 1] > max(0.012 * w, outside[k] * 0.25):
            hi += 1
        if not 0.045 * h < hi - lo < 0.39 * h:
            continue
        # The extremum is the outer ear, not a point on the cheek. Continue the
        # unobscured temple and jaw across the full lobe to recover the face profile.
        # Connecting the upper ear tip to one inset point makes a V in the face mesh.
        top, bottom = rows[lo], rows[hi]
        pad = max(4, round(h * 0.025))
        window = max(7, round(h * 0.105))
        temple = np.arange(max(valid[0], top - window), top - pad)
        jaw = np.arange(bottom + pad, min(valid[-1] + 1, bottom + window))
        if min(temple.size, jaw.size) < 4:
            continue
        support = np.concatenate((temple, jaw))
        yn = (support - eye_y) / h
        poly = np.polyfit(yn, edge[support], 2)
        segment = np.arange(max(valid[0], top - pad), min(valid[-1], bottom + pad) + 1)
        predicted = np.polyval(poly, (segment - eye_y) / h)
        protrusion = predicted - edge[segment]
        if np.max(protrusion) < 0.028 * w or np.sum(protrusion > 0.015 * w) < max(3, h * 0.03):
            continue
        bulge = np.flatnonzero(protrusion > max(0.8, 0.004 * w))
        first, last = max(0, bulge[0] - 2), min(len(segment) - 1, bulge[-1] + 2)
        indices = np.unique(np.r_[first : last : max(2, round(h * 0.02)), last])
        if len(indices) < 2:
            continue
        ys = segment[indices]
        xs = np.clip(predicted[indices], 0, w - 1)
        if side == "right":
            xs = w - 1 - xs
        cuts.append(
            {
                "id": "ear_r" if side == "left" else "ear_l",
                "group": "Ears",
                "tags": ["ear"],
                "image_side": side,
                "cheek_edge": [[float(x), int(y)] for x, y in zip(xs, ys)],
            }
        )
    return cuts


def _garment_details(part):
    # Require a closed outline, compact silhouette, and a distinct local interior colour.
    # Avoid counting holes in the garment, seams and open strokes as movable buttons.
    h, w = part.shape[:2]
    lab = cv2.cvtColor(part[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    opaque = part[..., 3] > 230
    contours = cv2.findContours(
        cv2.Canny(part[..., :3], 45, 110), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    chosen = []
    candidates = []
    circles = cv2.HoughCircles(
        cv2.cvtColor(part[..., :3], cv2.COLOR_RGB2GRAY),
        cv2.HOUGH_GRADIENT,
        1,
        max(6, w // 25),
        param1=90,
        param2=22,
        minRadius=max(3, round(w * 0.014)),
        maxRadius=max(5, round(min(w, h) * 0.09)),
    )
    if circles is not None:
        angles = np.linspace(0, 2 * np.pi, 96, endpoint=False)
        cos, sin = np.cos(angles), np.sin(angles)
        edge = cv2.dilate(cv2.Canny(part[..., :3], 45, 100), np.ones((3, 3), np.uint8)) > 0
        for cx, cy, radius in circles[0]:
            radii = np.arange(
                max(3, round(radius * 0.92)), min(round(radius * 1.8), round(0.095 * min(w, h))) + 1
            )
            if len(radii):
                ys = np.clip(np.rint(cy + radii[:, None] * sin).astype(int), 0, h - 1)
                xs = np.clip(np.rint(cx + radii[:, None] * cos).astype(int), 0, w - 1)
                matched = radii[edge[ys, xs].mean(axis=1) > 0.58]
                if len(matched):
                    radius = float(matched[-1])
            diameter = round(radius * 2) + 1
            candidates.append(
                (round(cx - radius), round(cy - radius), diameter, diameter, 0.78 * diameter**2)
            )
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        candidates.append((*cv2.boundingRect(contour), cv2.contourArea(contour)))
    for x, y, pw, ph, area in candidates:
        if (
            min(pw, ph) < max(6, 0.018 * w)
            or max(pw, ph) > 0.2 * min(w, h)
            or not 0.65 < pw / ph < 1.45
            or area < 0.60 * pw * ph
        ):
            continue
        cx, cy = x + (pw - 1) / 2, y + (ph - 1) / 2
        if any(
            abs(cx - a) < max(pw, wa) * 0.7 and abs(cy - b) < max(ph, ha) * 0.7
            for a, b, wa, ha in chosen
        ):
            continue
        pad = max(3, round(0.28 * max(pw, ph)))
        if x < pad or y < pad or x + pw + pad > w or y + ph + pad > h:
            continue
        roi = np.s_[y - pad : y + ph + pad, x - pad : x + pw + pad]
        if not opaque[roi].all():
            continue
        local = lab[roi]
        yy, xx = np.ogrid[: local.shape[0], : local.shape[1]]
        rr = ((xx - pad - (pw - 1) / 2) / (pw / 2)) ** 2 + (
            (yy - pad - (ph - 1) / 2) / (ph / 2)
        ) ** 2
        ring = local[(rr > 1.37) & (rr < 1.9)]
        if len(ring) < 8:
            continue
        backing = np.median(ring, axis=0)
        residual = np.linalg.norm(local - backing, axis=2)
        if (
            np.median(residual[rr < 0.64]) < 25
            or np.median(np.linalg.norm(ring - backing, axis=1)) > 18
        ):
            continue
        chosen.append((cx, cy, pw, ph))
        if len(chosen) == 12:
            break
    cuts = []
    for i, (x, y, pw, ph) in enumerate(sorted(chosen, key=lambda c: c[1]), 1):
        cuts.append(
            {
                "id": f"detail_{i}",
                "group": "PinnedAccessory",
                "solid": True,
                "ellipse": [x, y, pw * 0.55, ph * 0.55],
            }
        )
        # A pendant below a brooch shares its anchor but swings independently.
        l = max(0, round(x - pw))
        r = min(w, round(x + pw))
        top = round(y + ph * 0.48)
        end = min(h, round(top + ph * 5))
        if r - l < pw or end - top < ph or pw < w * 0.065:
            continue
        local = lab[top:end, l:r]
        border = np.concatenate((local[:, : max(1, pw // 7)], local[:, -max(1, pw // 7) :]), axis=1)
        background = np.median(border, axis=1)
        distinct = (np.linalg.norm(local[..., 1:] - background[:, None, 1:], axis=2) > 12) & opaque[
            top:end, l:r
        ]
        distinct = cv2.dilate(distinct.astype(np.uint8), np.ones((3, 3), np.uint8))
        contours = cv2.findContours(
            distinct.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]
        for c in sorted(contours, key=cv2.contourArea, reverse=True):
            bx, by, bw, bh = cv2.boundingRect(c)
            if (
                by > ph * 0.2
                or bh < ph
                or not 0.10 * pw < bw < 1.2 * pw
                or bx < 2
                or bx + bw > r - l - 2
                or abs(l + bx + bw / 2 - x) > 0.40 * pw
                or cv2.contourArea(c) < 0.28 * bw * bh
            ):
                continue
            points = cv2.approxPolyDP(c, max(1, pw * 0.025), True)[:, 0].astype(int) + [l, top]
            cuts.append(
                {
                    "id": f"pendant_{i}",
                    "group": "SwingRibbon",
                    "solid": True,
                    "polygon": points.tolist(),
                }
            )
            break
    return cuts


def propose_parts(layers, folder, *, skip=()):
    by_id = {e.get("id"): e for e in layers}
    whites = [e["rect"] for e in layers if {"eye", "white"} <= set(e.get("tags", []))]
    eye_y = np.mean([r["top"] + r["height"] / 2 for r in whites]) if whites else None
    specs = {}
    for key, e in by_id.items():
        if key in skip or key not in (
            "face",
            "fringe",
            "underhair",
            "shirt",
            "outer_garment",
            "bodice",
            "obi",
        ):
            continue
        with Image.open(folder / e["image"]["path"]) as source:
            part = np.asarray(source.convert("RGBA"))
        if key == "face" and eye_y is not None:
            cuts = _ears(
                part[..., 3], (eye_y - e["rect"]["top"]) * part.shape[0] / e["rect"]["height"]
            )
        elif key in ("fringe", "underhair"):
            cuts = _hair_tips(part[..., 3], key == "underhair")
        elif key != "face":
            h, w = part.shape[:2]
            scale = min(1.0, 820 / max(h, w))
            if scale < 1:
                sample = cv2.resize(
                    part,
                    (max(1, round(w * scale)), max(1, round(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
                cuts = [
                    _coordinates(c, [w / sample.shape[1], h / sample.shape[0]])
                    for c in _garment_details(sample)
                ]
            else:
                cuts = _garment_details(part)
            for c in cuts:
                c["id"] = key + "_" + c["id"]
        else:
            continue
        if cuts:
            specs[key] = {"size": list(part.shape[:2][::-1]), "cuts": cuts}
    return specs
