"""Check that painted lips retain visible volume during the onset of speech."""

import base64
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..models.schemas import LayoutLayer
from ..packaging.psd_builder import visible_in_neutral_pose
from ..rigging.lips import mouth_transition
from .review import _renderer


def _broken_roof(mask):
    """Find split runs of opacity, including a tooth cut touching the outside.

    Checking the tooth layer alone misses pale enamel that was never
    extracted. Count only interruptions followed by a solid dark cavity.
    """
    y, x = np.nonzero(mask)
    if not len(x):
        return {}
    w, h = int(np.ptp(x) + 1), int(np.ptp(y) + 1)
    if w < 20 or h < max(10, w * 0.15):
        return {}
    roof = int(y.min() + h * 0.30)
    first = mask.argmax(0)
    yy, xx = np.indices(mask.shape)
    span = (xx > x.min() + w * 0.14) & (xx < x.max() - w * 0.14)
    holes = span & (yy < roof) & (yy >= first) & ~mask & mask[roof]
    columns = int(np.count_nonzero(holes.sum(0) > h * 0.028))
    return {
        "interrupted_columns": columns,
        "width": w,
        "fraction": round(columns / w, 5),
        "status": "review" if columns >= 0.12 * w else "pass",
    }


def measure_mouth_backing(manifest_path: Path) -> dict:
    """Locate transparent holes below moving teeth or tongue, even for line-art lips."""
    layers = [
        layer
        for layer in json.loads(manifest_path.read_bytes())["layers"]
        if not layer.get("reference") and not layer.get("variant")
    ]
    bases = [
        layer
        for layer in layers
        if {"mouth", "open"}.issubset(layer.get("tags", []))
        and not {"upperlip", "lowerlip"}.intersection(layer["tags"])
    ]
    if len(bases) != 1:
        return {"status": "not_applicable", "reason": "No unambiguous cavity"}
    cavity = bases[0]
    rect = cavity["rect"]
    with Image.open(manifest_path.parent / cavity["image"]["path"]) as src:
        alpha = src.convert("RGBA").getchannel("A")
        alpha.thumbnail((1024, 1024))
    backing = np.asarray(alpha) >= 128
    rows = []
    for child in layers:
        if not {"tongue", "teeth"}.intersection(child.get("tags", [])):
            continue
        box = child["rect"]
        with Image.open(manifest_path.parent / child["image"]["path"]) as src:
            # Register both surfaces in cavity space. Ignore the soft lip contour
            # and tooth highlights where a fractional edge can be intentional.
            sx, sy = src.width / box["width"], src.height / box["height"]
            x = (rect["left"] - box["left"]) * sx
            y = (rect["top"] - box["top"]) * sy
            extent = (x, y, x + rect["width"] * sx, y + rect["height"] * sy)
            mask = (
                src.convert("RGBA")
                .getchannel("A")
                .transform(alpha.size, Image.Transform.EXTENT, extent, Image.Resampling.BILINEAR)
            )
        solid = np.uint8(np.asarray(mask) >= 224)
        core = cv2.erode(solid, np.ones((3, 3), np.uint8), borderValue=0).astype(bool)
        count = int(core.sum())
        if count >= 16:
            holes = int((core & ~backing).sum())
            rows.append(
                {
                    "layer": child.get("id") or child.get("name"),
                    "core_pixels": count,
                    "unbacked_pixels": holes,
                    "unbacked_fraction": round(holes / count, 5),
                }
            )
    roof = _broken_roof(backing)
    if not rows:
        return {
            "status": "review" if roof.get("status") == "review" else "not_applicable",
            "reason": "No measurable moving interior",
            "source_roof": roof,
        }
    return {
        "status": "review"
        if roof.get("status") == "review" or any(r["unbacked_fraction"] > 0.25 for r in rows)
        else "pass",
        "source_roof": roof,
        "sample_size": list(alpha.size),
        "parts": rows,
    }


def _reference_crop(layout, folder, box, size):
    source = next((row for row in layout["layers"] if row.get("reference")), None)
    rows = (
        [source]
        if source
        else [
            row
            for row in layout["layers"]
            if visible_in_neutral_pose(LayoutLayer.model_validate(row))
        ]
    )
    result = Image.new("RGBA", size)
    for row in rows:
        rect = row["rect"]
        x, y = rect["left"], rect["top"]
        if (
            box[2] <= x
            or box[3] <= y
            or box[0] >= x + rect["width"]
            or box[1] >= y + rect["height"]
        ):
            continue
        with Image.open(folder / row["image"]["path"]) as raw:
            fx, fy = raw.width / rect["width"], raw.height / rect["height"]
            extent = ((box[0] - x) * fx, (box[1] - y) * fy, (box[2] - x) * fx, (box[3] - y) * fy)
            crop = raw.convert("RGBA").transform(
                size, Image.Transform.EXTENT, extent, Image.Resampling.BILINEAR
            )
            opacity = row.get("opacity", 1)
            if opacity != 1:
                crop.putalpha(crop.getchannel("A").point(lambda a, fade=opacity: round(a * fade)))
            result.alpha_composite(crop)
    return result, "original" if source else "neutral_layer_composite"


def measure_lip_transition(web: Path, manifest_path: Path, output: Path | None = None) -> dict:
    layout = json.loads(manifest_path.read_bytes())
    layers = [row for row in layout["layers"] if not row.get("reference")]
    mode = mouth_transition(layers, manifest_path.parent)["mode"]
    if mode == "native":
        return {
            "status": "not_applicable",
            "reason": "Closed mouth is a line or has no distinct painted lip",
        }
    lips = [
        row["rect"] for row in layers if "mouth" in row.get("tags", ()) and not row.get("variant")
    ]
    left, top = min(r["left"] for r in lips), min(r["top"] for r in lips)
    right = max(r["left"] + r["width"] for r in lips)
    bottom = max(r["top"] + r["height"] for r in lips)
    width = right - left
    box = (left - width * 0.28, top - width * 0.25, right + width * 0.28, bottom + width * 0.25)
    apertures = (0, 0.05, 0.08, 0.10, 0.16, 0.24, 0.35, 0.7, 1)
    frames = []
    with _renderer(web) as (page, digest):
        for aperture in apertures:
            raw = page.evaluate("v => capturePose(v)", {"ParamMouthOpenY": aperture})
            with Image.open(io.BytesIO(base64.b64decode(raw))) as frame:
                sx = frame.width / layout["canvas"]["width"]
                sy = frame.height / layout["canvas"]["height"]
                frames.append(
                    frame.crop(
                        tuple(round(v * s) for v, s in zip(box, (sx, sy, sx, sy), strict=True))
                    ).convert("RGBA")
                )
    reference, reference_kind = _reference_crop(layout, manifest_path.parent, box, frames[0].size)
    images = [reference, *frames]
    values = [
        cv2.cvtColor(np.asarray(tile)[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
        for tile in images
    ]
    yy, xx = np.indices(values[0].shape[:2])
    xx, yy = xx / sx + box[0], yy / sy + box[1]
    inside = (left <= xx) & (xx <= right) & (top <= yy) & (yy <= bottom)
    opaque = np.asarray(reference)[..., 3] >= 128
    if np.count_nonzero(opaque & ~inside) < 6:
        return {"status": "not_applicable", "reason": "No adjacent visible skin to sample"}
    # Learn colour from the artist's reference, independently of the compiled
    # rest pose. A dropped neutral lip must not become its own passing baseline.
    skin = np.median(values[0][opaque & ~inside], axis=0)
    difference = values[0] - skin
    colored = inside & opaque & (np.linalg.norm(difference, axis=2) > 32)
    if colored.sum() < 8:
        return {
            "status": "not_applicable",
            "reason": "Neutral lip paint is indistinguishable from skin",
        }
    direction = np.median(difference[colored], axis=0)
    direction /= max(np.linalg.norm(direction), 1)
    threshold = max(19, 0.52 * np.median(difference[colored] @ direction))
    areas, corner_runs = [], []
    neutral_cols = np.flatnonzero(colored.any(axis=0))
    span = neutral_cols[-1] - neutral_cols[0] + 1
    # Look for a third separated ink run near either mouth corner. Two runs can
    # be the legitimate upper and lower edges of an opening mouth.
    corners = [
        x for x in neutral_cols if min(x - neutral_cols[0], neutral_cols[-1] - x) <= span * 0.18
    ]
    for tile, lab in zip(images, values, strict=True):
        rim = (np.asarray(tile)[..., 3] >= 128) & ~inside
        delta = lab - (np.median(lab[rim], axis=0) if rim.any() else skin)
        strength = delta @ direction
        paint = (
            inside
            & (np.asarray(tile)[..., 3] >= 128)
            & (strength > threshold)
            & (strength > 0.64 * np.linalg.norm(delta, axis=2))
        )
        areas.append(int(paint.sum()))
        multiple = 0
        for x in corners:
            starts = np.flatnonzero(np.diff(np.r_[False, paint[:, x], False].astype(np.int8)) == 1)
            ends = np.flatnonzero(np.diff(np.r_[False, paint[:, x], False].astype(np.int8)) == -1)
            multiple += np.count_nonzero(ends - starts >= 2) >= 3
        corner_runs.append(float(multiple / max(1, len(corners))))
    if areas[0] < 8:
        return {"status": "not_applicable", "reason": "Too few coloured pixels in the rest pose"}
    source_area, areas = areas[0], areas[1:]
    source_corner, corner_runs = corner_runs[0], corner_runs[1:]
    retention = [v / source_area for v in areas]
    early = min(v for a, v in zip(apertures, retention, strict=True) if 0 < a <= 0.16)
    extra = max(0, max(corner_runs) - source_corner)
    checks = {
        "neutral_matches_source_paint": 0.67 <= retention[0] <= 1.50,
        "small_open_paint": early >= 0.48,
        "extra_corner_contours": extra <= 0.25,
    }
    if output:
        preview = Image.new("RGB", (180 * len(images), 134), (24, 28, 36))
        draw = ImageDraw.Draw(preview)
        captions = [
            "Source",
            *(f"{a:.2f}   paint {f:.0%}" for a, f in zip(apertures, retention, strict=True)),
        ]
        for i, (tile, caption) in enumerate(zip(images, captions, strict=True)):
            pic = tile.resize((164, 105), Image.Resampling.LANCZOS)
            preview.paste(pic, (i * 180 + 8, 23), pic)
            draw.text((i * 180 + 8, 4), caption, fill="white")
        preview.save(output)
    return {
        "status": "pass" if all(checks.values()) else "review",
        "checks": checks,
        "model_sha256": digest,
        "mode": mode,
        "reference": reference_kind,
        "reference_paint_px": source_area,
        "neutral_paint_fraction_of_reference": round(retention[0], 4),
        "minimum_early_paint_fraction": round(early, 4),
        "extra_corner_contour_fraction": round(extra, 4),
        "samples": [
            {
                "open": a,
                "paint_px": p,
                "reference_paint_fraction": round(f, 4),
                "corner_columns_with_three_contours": round(c, 4),
            }
            for a, p, f, c in zip(apertures, areas, retention, corner_runs, strict=True)
        ],
    }
