"""Cut long hanging fabric along its centreline, preserving one material coordinate.

Each piece retains the same colour in the join. A concealed opaque overlap
absorbs subpixel sampler error, while the contour uses alpha-complementary
mattes so a second rim does not appear at the cut.
"""

from __future__ import annotations

import hashlib
import json

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from ..models.schemas import LayoutLayer
from ..packaging.psd_builder import visible_in_neutral_pose
from ..rigging.sleeve_clasps import is_shoulder_drape
from .strand_flow import _plate


def strip_guide(layer, alpha, visible=None):
    """Measure single, predominantly descending strips, and reject bridged panels."""
    x, y, w, h = cv2.boundingRect(np.uint8(alpha >= 96))
    if min(w, h) < 5 or h < 48:
        return None
    rect = layer["rect"]
    width, height = rect["width"], rect["height"]
    mask = alpha[y : y + h] >= 96
    left, right = mask.argmax(1), mask.shape[1] - mask[:, ::-1].argmax(1)
    row_fill = mask.sum(1)
    if not row_fill.all():
        return None
    density = row_fill / (right - left)
    # Two loose tails on a single backing get different mounts and must
    # be separated before rigging. A short V cut at the tip is fine.
    if (density < 0.67).mean() > 0.09 or np.median(row_fill) * width / alpha.shape[
        1
    ] > 0.27 * height:
        return None
    fraction = (np.arange(h) + 0.5 + y) / len(alpha)
    center = (left + right) * 0.5
    # A lopsided fork should not introduce a kink at the shorter lobe.
    valid = (density >= 0.8) & (row_fill >= np.median(row_fill) * 0.28)
    if valid.sum() < 0.8 * h:
        return None
    limit = int(h * 0.95)
    valid[limit:] = False
    center = np.interp(fraction, fraction[valid], center[valid])
    smooth = gaussian_filter1d(center / alpha.shape[1], max(1.0, h / 42), mode="nearest")
    grid = np.linspace(0, 1, 49)
    line = np.interp(grid, fraction, smooth)
    line[-2:] = line[-3] + (line[-3] - line[-6]) * (np.arange(1, 3) / 3)
    length = np.hypot(np.diff(line) * width, np.diff(grid) * height).sum()
    emerging = None
    if visible is not None:
        fraction_open = ((visible[y : y + h] >= 96) & mask).sum(1) / row_fill
        # Use the first sustained opening of the free end. Small pinholes
        # between layers above that opening must not move the bending zone.
        obscure = gaussian_filter1d(fraction_open, max(1.0, h * 0.017)) < 0.36
        closed = np.flatnonzero(obscure & (fraction < 0.87))
        emerging = float(fraction[closed[-1]]) if len(closed) else 0.0
    return {
        "role": "ribbon",
        "centre_x": line.round(6).tolist(),
        "arc_px": round(float(length), 3),
        "width_px": round(float(np.median(row_fill) * width / alpha.shape[1]), 3),
        "size": [width, height],
        "exit": round(emerging, 5) if emerging is not None else None,
        "root_x": float(line[0]),
        "tip_x": float(line[-1]),
    }


def measure_strips(layers, asset_dir, decisions, canvas):
    from ..rigging.part_controls import describe

    size = tuple(int(canvas[k]) for k in ("width", "height"))
    targets = {}
    for layer in layers:
        key = layer["id"]
        spec = describe(layer)
        tags = set(layer["tags"])
        # A mounted veil is skinned to the arm, even when its silhouette
        # also admits a long centreline. Never seed a second set of mesh
        # keys there. The hanging solver still bends it about its clasp.
        if is_shoulder_drape(layer):
            continue
        if not spec or spec[2] != "ribbon" or tags & {"ear", "pendant", "rigid"}:
            continue
        if (
            decisions.get(key) not in (None, "fabric")
            or "ribbon" not in tags
            and decisions.get(key) != "fabric"
        ):
            continue
        if layer["rect"]["height"] < size[1] * 0.09 or layer.get("variant"):
            continue
        targets[key] = layer
    if not targets:
        return {}
    # A rear strip needs a late bend near its first visible section.
    coverage = np.zeros(size[::-1], np.float32)
    result = {}
    for layer in reversed(layers):
        if not visible_in_neutral_pose(LayoutLayer.model_validate(layer)):
            continue
        key = layer["id"]
        matte = np.asarray(_plate(asset_dir, layer, size).getchannel("A"))
        if key in targets:
            x, y, w, h = [round(layer["rect"][i]) for i in ("left", "top", "width", "height")]
            if x >= 0 and y >= 0 and x + w <= size[0] and y + h <= size[1]:
                cropped = np.s_[y : y + h, x : x + w]
                ink = matte[cropped]
                guide = strip_guide(layer, ink, ink * (1 - coverage[cropped]))
                if guide:
                    result[key] = guide
            targets.pop(key)
            if not targets:
                break
        coverage += (1 - coverage) * (matte / np.float32(255))
    return result


def _partition(alpha, cuts, half):
    """Front-to-back, including antialiasing and room for texture filtering."""
    y = np.arange(len(alpha))[:, None] + 0.5
    remaining = alpha.astype(np.float64)
    for cut in cuts:
        f = np.clip((cut + half - y) / (2 * half), 0, 1)
        top = np.rint(remaining * f * f * (3 - 2 * f))
        yield top.astype(np.uint8)
        remaining = np.where(
            top >= 255,
            255 * (y >= cut - half),
            np.rint(255 * (remaining - top) / np.maximum(1, 255 - top)),
        )
    yield remaining.astype(np.uint8)


def _breaks(guide):
    # Place the distal seam in the free section and the upper seam near
    # the onset of the bend. Keep a useful run of material in each panel.
    t = np.linspace(0, 1, len(guide["centre_x"]))
    path = np.column_stack([guide["centre_x"], t]) * guide["size"]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    arc /= arc[-1]
    start = np.interp(guide["exit"] or 0, t, arc)
    stations = [max(0.32, 0.66 * start), min(0.79, max(0.65, start + (1 - start) * 0.32))]
    return np.interp(stations, arc, t)


def section_strips(entries, layers, dest, materials, labels, canvas):
    """Split reviewed hanging fabric only. Other graphics keep their original hierarchy."""
    eligible = {
        s["id"]
        for s in entries
        if isinstance(s, dict) and s.get("role") == "ribbon" and s.get("sectional", True)
    }
    if not eligible:
        return {}
    guides = measure_strips(layers[::-1], dest, materials, canvas)
    existing = {s["id"] for s in layers}
    out = []
    records = {}
    for layer in layers:
        key = layer["id"]
        guide = guides.get(key)
        if key not in eligible or not guide or guide["arc_px"] < 8 * guide["width_px"]:
            out.append(layer)
            continue
        rect = layer["rect"]
        with Image.open(dest / layer["image"]["path"]) as im:
            ink = np.array(im.convert("RGBA"))
        h, w = ink.shape[:2]
        sy, sx = rect["height"] / h, rect["width"] / w
        cuts = np.rint(_breaks(guide) * h).astype(int)
        half = round(np.clip(guide["width_px"] * 0.16 / sy, 2, h * 0.027))
        segs = []
        proof = Image.new("RGBA", (w, h))
        title = labels[key]
        for i, (matte, name, label) in enumerate(
            zip(
                _partition(ink[:, :, 3], cuts, half),
                [key, key + "_mid", key + "_tip"],
                ["带根", "带身", "带尖"],
                strict=True,
            )
        ):
            if i and name in existing:
                raise ValueError(f"飘带分段 ID 冲突 {name}")
            existing.add(name)
            x, y, width, height = cv2.boundingRect(matte)
            if min(width, height) < 3:
                raise ValueError(f"{name} 分段没有足够的连续像素")
            patch = ink[y : y + height, x : x + width].copy()
            patch[:, :, 3] = matte[y : y + height, x : x + width]
            patch[patch[:, :, 3] == 0] = 0
            image = Image.fromarray(patch)
            proof.alpha_composite(image, (x, y))
            file = layer["image"]["path"].removesuffix(".png") + f"-section-{i}.png"
            if (dest / file).exists():
                raise ValueError(f"分段切片路径冲突 {file}")
            image.save(dest / file)
            box = dict(
                left=rect["left"] + sx * x,
                top=rect["top"] + sy * y,
                width=sx * width,
                height=sy * height,
            )
            out.append(
                dict(
                    layer,
                    id=name,
                    name=name,
                    rect=box,
                    image=dict(path=file, width=width, height=height),
                )
            )
            labels[name] = title + " · " + label
            materials[name] = materials[key]
            segs.append(
                dict(
                    layer=name,
                    rect=box,
                    offset=[sx * x, sy * y],
                    rgba_sha256=hashlib.sha256(patch.tobytes()).hexdigest(),
                )
            )
        error = int(np.abs(np.array(proof.getchannel("A")).astype(int) - ink[:, :, 3]).max())
        if error > 1:
            raise ValueError(f"飘带 {key} 分段后无法还原透明度")
        records[key] = dict(
            guide=guide,
            segments=segs,
            max_alpha_error=error,
            cuts_px=(cuts * sy).tolist(),
            blend_px=half * sy * 2,
        )
    layers[:] = out
    return records


def collect_strips(layers, asset_dir, decisions, canvas):
    records = asset_dir / "motion-surfaces.json"
    groups = json.loads(records.read_bytes()).get("strips", {}) if records.is_file() else {}
    table = {row["id"]: row for row in layers if row.get("id")}
    # A ribbon tag does not certify that a piece has a continuous medial
    # path. Keep short silk, unregistered drawings and opt-outs on their
    # original cloth solver. Only switch solvers with a verified cut receipt.
    result = {}
    seen = set()
    for carrier, group in groups.items():
        guide = group["guide"]
        full = np.array(guide["size"], float)
        t = np.linspace(0.0, 1.0, len(guide["centre_x"]))
        if len(group["segments"]) != 3:
            raise ValueError(f"飘带分件数量异常 {carrier}")
        for i, piece in enumerate(group["segments"]):
            key = piece["layer"]
            row = table.get(key)
            if row and is_shoulder_drape(row):
                raise ValueError(f"{key} 已由肩部挂点驱动，请从连续披帛原稿重新规划")
            if (
                not row
                or row["rect"] != piece["rect"]
                or key in seen
                or decisions.get(key) != "fabric"
                or "ribbon" not in row["tags"]
            ):
                raise ValueError(f"飘带挂点、分件或材质已变化，需重新规划 {key}")
            seen.add(key)
            with Image.open(asset_dir / row["image"]["path"]) as im:
                if hashlib.sha256(im.convert("RGBA").tobytes()).hexdigest() != piece["rgba_sha256"]:
                    raise ValueError(f"飘带原画已变化，需重新规划 {key}")
            offset = piece["offset"]
            w, h = [piece["rect"][k] for k in ("width", "height")]
            line = (
                np.interp((t * h + offset[1]) / full[1], t, guide["centre_x"]) * full[0] - offset[0]
            )
            arc = np.hypot(np.diff(line), np.diff(t * h)).sum()
            result[key] = dict(
                guide,
                strand=carrier,
                section=i,
                offset=offset,
                carrier=guide,
                origin=[piece["rect"][k] - offset[j] for j, k in enumerate(("left", "top"))],
                size=[w, h],
                centre_x=(line / w).round(6).tolist(),
                arc_px=float(arc),
                outline_px=float(
                    np.clip(
                        min(guide["width_px"] * 3.55, guide["arc_px"] / 7.1, arc / 2.32), 10, 108
                    )
                ),
                spacing_px=float(
                    np.clip(
                        min(guide["width_px"] * 1.83, guide["arc_px"] / 13.2, arc / 3.85), 7, 62
                    )
                ),
            )
    return result
