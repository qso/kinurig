"""Read the actual eye brushes at extremes of gaze, unilateral blink and brow movement."""

import base64
import io
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw

from ..models.schemas import LayoutManifest
from .review import _renderer


def measure_eye_paint(web, manifest, output):
    layout = LayoutManifest.model_validate_json(manifest.read_bytes())
    whites = [r for r in layout.layers if {"eye", "white"} <= set(r.tags) and not r.variant]
    if len(whites) != 2:
        return {"status": "not_applicable"}
    margin = max(r.rect.width for r in whites) * 0.86
    box = [
        max(0, min(r.rect.left for r in whites) - margin),
        max(0, min(r.rect.top for r in whites) - margin * 1.2),
        min(layout.canvas.width, max(r.rect.left + r.rect.width for r in whites) + margin),
        min(layout.canvas.height, max(r.rect.top + r.rect.height for r in whites) + margin * 0.65),
    ]
    poses = [
        ("Left", {"ParamEyeBallX": -1}),
        ("Front", {}),
        ("Right", {"ParamEyeBallX": 1}),
        ("Blink", {"ParamEyeLOpen": 0, "ParamEyeROpen": 0}),
        ("Wink", {"ParamEyeLOpen": 0}),
        ("Brows raised", {"ParamBrowRY": 0.8, "ParamBrowLY": 0.8}),
    ]
    with _renderer(web) as (page, sha):
        frames = page.evaluate(
            Path(__file__).with_suffix(".js").read_text(), {"poses": poses, "box": box}
        )
    rows = {e["name"]: e["meshes"] for e in frames}
    chart = Image.new("RGB", (960, 360), (39, 35, 46))
    draw = ImageDraw.Draw(chart)
    for i, frame in enumerate(frames):
        img = Image.open(io.BytesIO(base64.b64decode(frame["frame"]))).convert("RGBA")
        fit = min(316 / img.width, 151 / img.height)
        tile = img.resize(
            (round(img.width * fit), round(img.height * fit)), Image.Resampling.LANCZOS
        )
        col, row = i % 3 * 320, i // 3 * 180
        chart.paste(tile, (col + (320 - tile.width) // 2, row + 22), tile)
        draw.text((col + 8, row + 4), frame["name"])
    chart.save(output)
    checks = {}
    sides = {}
    evidence = manifest.parent / "eye-paint.json"
    unchanged = set()
    if evidence.is_file():
        details = json.loads(evidence.read_bytes())
        refreshed = details.get("sides", details)
        unchanged = {r.id for r in whites if r.id not in refreshed}
    for s in ("L", "R"):
        side_name = "left" if s == "L" else "right"
        side_layer = next((r for r in whites if side_name in r.tags), None)
        if side_layer and side_layer.id in unchanged:
            continue
        iris_ids = [k for k in rows["Front"] if re.fullmatch(rf"ArtMeshIrides{s}\d*", k)]
        lids = [k for k in rows["Blink"] if re.fullmatch(rf"ArtMeshEyeClose{s}\d*", k)]
        if not iris_ids or not lids:
            checks[s + "_meshes"] = False
            continue
        iris = max(iris_ids, key=lambda k: rows["Front"][k]["alpha_area"])
        lid = max(lids, key=lambda k: rows["Blink"][k]["alpha_area"])
        a, b = rows["Left"][iris], rows["Right"][iris]
        neutral = rows["Front"][iris]["alpha_area"]
        closed = rows["Blink"][iris]["alpha_area"] / max(0.01, neutral)
        wink = rows["Wink"][iris]["alpha_area"] / max(0.01, neutral)
        width = next(
            (r.rect.width for r in whites if ("left" if s == "L" else "right") in r.tags),
            whites[0].rect.width,
        )
        travel = abs(b["center_x"] - a["center_x"]) / max(1, width * a["rendered_scale"])
        edge = rows["Blink"][lid]
        lash_span = edge["detailed_columns"] / max(1, width * edge["rendered_scale"])
        checks[s + "_gaze"] = neutral > 2 and travel > 0.065
        checks[s + "_iris_hidden_in_blink"] = closed < 0.08
        checks[s + "_independent_wink"] = wink < 0.08 if s == "L" else wink > 0.85
        checks[s + "_painted_closed_line"] = lash_span > 0.36
        sides[s] = {
            "iris_mesh": iris,
            "closed_lid_mesh": lid,
            "gaze_travel_eye_widths": round(travel, 4),
            "closed_iris_fraction": round(closed, 4),
            "wink_iris_fraction": round(wink, 4),
            "closed_lash_contrast_widths": round(lash_span, 4),
        }
    return {
        "status": "pass" if checks and all(checks.values()) else "review",
        "model_sha256": sha,
        "sides": sides,
        "checks": checks,
    }
