"""Measure the painted jaw, lip angle and visible ear area on a lateral sweep."""

import base64
import io
import math

import numpy as np
from PIL import Image

from ..models.schemas import LayoutManifest
from .review import _chart, _focus, _renderer


def _paint_measurements(images):
    skin = np.asarray(images["skin"])[..., 3] > 100
    pixels = np.argwhere(skin)
    if len(pixels) < 75:
        return {}
    top, left = pixels.min(axis=0)
    bottom, right = pixels.max(axis=0)
    height, width = bottom - top, right - left
    if height < 16 or width < 12:
        return {}
    # Compare the cheek and lower jaw with its own local chord at 5% of face
    # height. An inward kink is positive; a convex chin remains zero.
    radius = max(2, round(height * 0.05))
    edges = {}
    for y in range(top + round(height * 0.53) - radius, top + round(height * 0.93) + radius + 1):
        line = np.flatnonzero(skin[y])
        if len(line):
            edges[y] = np.array([line[0], -line[-1]])
    kinks = [
        edges[y] - (edges[y - radius] + edges[y + radius]) / 2
        for y in edges
        if y - radius in edges and y + radius in edges
    ]
    result = {
        "skin_width_px": int(width + 1),
        "jaw_inset_fraction": float(max(0, np.max(kinks)) / width) if kinks else None,
    }
    lips = np.asarray(images["lips"])[..., 3].astype(float) / 255
    cols = np.flatnonzero(lips.sum(axis=0) > 0.55)
    if len(cols) >= 7:
        # Alpha-weighted mouth centre line, omitting the often antialiased tips.
        cols = cols[len(cols) // 10 : len(cols) - len(cols) // 10]
        weights = lips[:, cols].sum(axis=0)
        centers = np.arange(lips.shape[0]) @ lips[:, cols] / weights
        slope = np.polyfit(cols, centers, 1, w=np.sqrt(weights))[0]
        result["lip_line_degrees"] = float(math.degrees(math.atan(slope)))
    ears = {}
    for side in ("L", "R"):
        rgba = np.asarray(images["ear" + side], dtype=float) / 255
        tracer = np.maximum(0, np.minimum(rgba[..., 0], rgba[..., 2]) - rgba[..., 1])
        weight = tracer * rgba[..., 3]
        area = float(weight.sum())
        if area >= 1:
            ears[side] = {
                "visible_px": round(area, 2),
                "center_x_px": round(
                    float(weight.sum(axis=0) @ np.arange(weight.shape[1]) / area), 2
                ),
            }
    result["ears"] = ears
    return result


def measure_lateral_turn(web, manifest_path, output=None, previous=None, yaw=35, ear_mounts=()):
    layout = LayoutManifest.model_validate_json(manifest_path.read_bytes())
    face = next((row for row in layout.layers if row.tags == ["face"] and not row.reference), None)
    if not face:
        return {"status": "not_applicable", "reason": "No face paint"}
    box = _focus(layout, [face.id], 0.27)
    frames = []
    samples = []
    sources = []
    solid = [
        m["ear"].removeprefix("mesh:") for m in ear_mounts if m.get("occlusion") == "face_geometry"
    ]
    for label, source in [("Previous", previous), ("Current", web)]:
        if not source:
            continue
        row = []
        with _renderer(source) as (page, sha):
            sources.append({"label": label, "model_sha256": sha})
            for angle in (-yaw, 0, yaw):
                pose = {
                    "ParamAngleX": angle,
                    "ParamBodyAngleX": angle / 6,
                    "ParamEyeBallX": angle / 60,
                }
                encoded = page.evaluate("v => yawSurfaces(v)", {"values": pose, "box": box})
                pictures = {
                    k: Image.open(io.BytesIO(base64.b64decode(v))).convert("RGBA")
                    for k, v in encoded.items()
                }
                sample = {"source": label, "yaw": angle, **_paint_measurements(pictures)}
                if solid and label == "Current":
                    sample["ear_opacity"] = page.evaluate("names => earOpacity(names)", solid)
                samples.append(sample)
                row.append((f"Yaw {angle:+g}", pictures["composite"]))
        frames.append((label, row))
    if output:
        _chart(frames, output)
    measurements = {}
    for model in sources:
        posed = [s for s in samples if s["source"] == model["label"]]
        neutral = posed[1]
        summary = {}
        if all(s.get("jaw_inset_fraction") is not None for s in posed):
            summary["added_jaw_inset_fraction"] = (
                max(s["jaw_inset_fraction"] for s in posed) - neutral["jaw_inset_fraction"]
            )
        if all("lip_line_degrees" in s for s in posed):
            summary["peak_lip_slope_change_degrees"] = max(
                abs(s["lip_line_degrees"] - neutral["lip_line_degrees"]) for s in posed
            )
        ears = neutral.get("ears", {})
        if len(ears) == 2:
            order = sorted(ears, key=lambda side: ears[side]["center_x_px"])
            summary["far_ear_visible_fraction"] = {
                side: s.get("ears", {}).get(side, {}).get("visible_px", 0)
                / ears[side]["visible_px"]
                for side, s in zip(order, (posed[0], posed[2]), strict=True)
                if ears[side]["visible_px"] >= 5
            }
        measurements[model["label"]] = summary
    active = measurements["Current"]
    checks = {}
    if "added_jaw_inset_fraction" in active:
        checks["jaw_contour"] = active["added_jaw_inset_fraction"] <= 0.025
    if "peak_lip_slope_change_degrees" in active:
        checks["mouth_axis"] = active["peak_lip_slope_change_degrees"] <= 11
    far_ears = active.get("far_ear_visible_fraction", {})
    guided = [
        v
        for side, v in far_ears.items()
        if any(m["ear"].removeprefix("mesh:").startswith("ArtMeshEars" + side) for m in ear_mounts)
    ]
    if guided and yaw >= 24:
        checks["far_ear_recedes"] = max(guided) <= 0.60
    if solid and yaw >= 24:
        # A disappearing ear alone cannot prove that the cheek covers it.
        # Check the opacity of the actual child after all inherited warps.
        checks["ear_opacity_preserved"] = all(
            (s["ear_opacity"].get(mesh) or 0) >= 0.99
            for s in samples
            if s["source"] == "Current"
            for mesh in solid
        )
    return {
        "status": ("pass" if all(checks.values()) else "review") if checks else "not_applicable",
        "sources": sources,
        "model_sha256": sources[-1]["model_sha256"],
        "method": "Painted alpha and native draw-order occlusion at desktop preview resolution. Yaw +/- with body yaw/6 and gaze yaw/60. Jaw compares inward curvature relative to neutral. Ear area is the visible equivalent opaque pixel count.",
        "samples": samples,
        "measurements": measurements,
        "checks": checks,
    }
