"""Place registered secondary garment passes at explicit depths in the body stack."""

import hashlib
import json
import re

import cv2
import numpy as np
from PIL import Image

from .anatomy import read_pass


def install_garment_plates(folder, size, plates, plan):
    """Consume only registered local assets. Plans are relative to the art directory.

    A parent such as a train can own paint both behind the legs and in front
    of the belt. Coalesce depth slots so the artist's order within one slot
    does not reverse when several overlays have the same anchor.
    """
    spec = json.loads(plan.read_bytes())
    parent = folder / "layer4.png"
    if spec.get("parent_sha256") != hashlib.sha256(parent.read_bytes()).hexdigest():
        raise ValueError("外层衣料已经重绘，需要重新配准前后片")
    for placement in spec.get("stack", []):
        names = [row[0] for row in plates]
        row = plates.pop(names.index(placement["move"]))
        pos = [r[0] for r in plates].index(placement["after"])
        plates.insert(pos + 1, row)
    existing = [row[0] for row in plates]
    ids = set(existing)
    slots = [[] for _ in range(len(plates) + 1)]
    if not spec.get("pieces"):
        raise ValueError("衣料细拆方案缺少绘面")
    for item in spec["pieces"]:
        key = item["id"]
        if key in ids or not re.fullmatch(r"[a-zA-Z0-9_]{1,80}", key):
            raise ValueError(f"衣料图层名称无效或重复 {key}")
        ids.add(key)
        relative = item["pass"]
        directory = (plan.parent / relative).resolve()
        if not directory.is_relative_to(plan.parent.resolve()):
            raise ValueError("分层绘面路径越界")
        index = int(item["layer"])
        image = (directory / f"layer{index}.png").resolve()
        if (
            not image.is_relative_to(directory)
            or hashlib.sha256(image.read_bytes()).hexdigest() != item["sha256"]
        ):
            raise ValueError(f"衣料绘面已变化 {key}")
        with Image.open(image) as im:
            if im.width * im.height > 16_000_000:
                raise ValueError("衣料分层超过 16 MP")
        part = read_pass(directory, index, size, semantic_tag=item.get("material", ""))
        if "clip" in item:
            contour = np.asarray(item["clip"], dtype=float)
            if (
                contour.ndim != 2
                or len(contour) < 3
                or contour.shape[1] != 2
                or not np.all((contour >= 0) & (contour <= 1))
            ):
                raise ValueError(f"无效的衣料绘面轮廓 {key}")
            mask = np.zeros(part.shape[:2], dtype=np.uint8)
            cv2.fillPoly(
                mask, [np.rint(contour * size * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4
            )
            part[..., 3] = np.rint(part[..., 3] * (mask / 255))
            part[part[..., 3] == 0] = 0
        if np.count_nonzero(part[..., 3] > 48) < 16:
            raise ValueError(f"衣料绘面缺少有效像素 {key}")
        if "before" in item:
            pos = existing.index(item["before"])
        elif "after" in item:
            pos = existing.index(item["after"]) + 1
        elif item.get("depth") in ("front", "back"):
            pos = len(existing) if item["depth"] == "front" else 0
        else:
            raise ValueError(f"需要标明衣料遮挡顺序 {key}")
        slots[pos].append((key, part, " ".join(item["tags"]), "Body/Clothes/" + item["group"]))
    ordered = []
    for i, row in enumerate(plates):
        ordered.extend(slots[i])
        ordered.append(row)
    plates[:] = ordered + slots[-1]


def restore_approved_strokes(plan, plates, source):
    """Register artist-traced seams against the approved full canvas, before meshing.

    Rectangular reset windows affect the selected plate only. Paths describe
    actual visible contours. No colour passes into an occluded part.
    """
    spec = json.loads(plan.read_bytes())
    if not spec.get("strokes"):
        return
    if (
        spec.get("source_rgba_sha256")
        != hashlib.sha256(memoryview(np.ascontiguousarray(source))).hexdigest()
    ):
        raise ValueError("勾线底稿与角色原图不一致")
    layers = {name: art for name, art, _, _ in plates}
    size = np.array(source.shape[:2][::-1])
    for stroke in spec["strokes"]:
        key = stroke["id"]
        if "new" in stroke:
            if key in layers or not re.fullmatch(r"[a-zA-Z0-9_]{1,80}", key):
                raise ValueError("重复的衣料细节名称")
            layers[key] = np.zeros_like(source)
            plates.append(
                (key, layers[key], " ".join(stroke["new"]["tags"]), stroke["new"]["group"])
            )
        part = layers[key]
        for reset in stroke.get("clear", []):
            bounds = np.asarray(reset)
            if bounds.shape != (4,) or not np.all((bounds >= 0) & (bounds <= 1)):
                raise ValueError("局部清稿范围超出画布")
            l, t, r, b = np.rint(bounds * np.tile(size, 2)).astype(int)
            part[t:b, l:r] = 0
        for ring in stroke["contours"]:
            coords = np.asarray(ring, dtype=float)
            if (
                coords.ndim != 2
                or coords.shape[1] != 2
                or len(coords) < 3
                or not np.all((coords >= 0) & (coords <= 1))
            ):
                raise ValueError("局部勾线范围超出画布")
            mask = np.zeros(source.shape[:2], np.uint8)
            cv2.fillPoly(
                mask, [np.rint(coords * size * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4
            )
            pixels = mask > 0
            if not np.any(pixels & (source[..., 3] > 64)):
                raise ValueError(f"局部选区未覆盖原画 {key}")
            # Do not cut a translucent seam through opaque fabric when the
            # traced patch spans only part of the parent.
            alpha = part[..., 3][pixels].copy()
            part[pixels] = source[pixels]
            part[..., 3][pixels] = np.maximum(
                alpha, np.rint(part[..., 3][pixels] * (mask[pixels] / 255))
            )
