"""Before rigging, show the actual separated artwork on light and dark backgrounds."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .head_lips import measure_mouth_backing
from .rear_hair import contact_history, inspect_rear
from .visual_qa import qa_font

_GROUPS = (
    ("五官", "face", {"eye", "brow", "nose", "face", "ear"}),
    ("口腔", "mouth", {"mouth", "teeth", "tongue", "upperlip", "lowerlip"}),
    ("发束", "hair", {"hair", "headwear"}),
)
_PER_PAGE = 24


def _inspect(im, row, sr):
    alpha = np.asarray(im.getchannel("A"))
    rect = row["rect"]
    density = [round(n / rect[k], 2) for n, k in zip(im.size, ("width", "height"), strict=True)]
    # Look for detached islands that still contain visible ink. Eyebrows,
    # highlights and hair splits may have several intended islands.
    peak = int(alpha.max())
    mask = np.uint8(alpha >= max(1, min(96, peak // 2)))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = sorted(map(int, stats[1:, cv2.CC_STAT_AREA]), reverse=True)
    key = row.get("id") or row["name"]
    tags = set(row["tags"])
    warnings = []
    if len(areas) > 1 and areas[1] >= max(8, areas[0] * 0.07):
        warnings.append("多块")
    if min(density) < 1.5 and (
        "face" in tags or {"hair", "front"} <= tags or "iris" in tags or "mouth" in tags
    ):
        warnings.append("看近景")
    if "hair" in tags and np.count_nonzero(mask[:, 0] | mask[:, -1]) > im.height * 0.33:
        warnings.append("查侧边")
    return {
        "id": key,
        "name": row["name"],
        "tags": sorted(tags),
        "texture_px": list(im.size),
        "logical_size": [rect["width"], rect["height"]],
        "density": density,
        "alpha_peak": peak,
        "pieces_px": areas[:8],
        "pieces": len(areas),
        "notes": warnings,
        "upscale": sr.get(key, {}).get("status"),
        "empty": not peak and row.get("visible", True) and row.get("opacity", 1) > 0,
    }


def _board(folder, name, rows, part, new_file):
    n = min(len(rows), 3)
    w, h = 506, 315
    sheet = Image.new("RGB", (w * n + 10, h * ((len(rows) + n - 1) // n) + 96), "#eff1f6")
    draw = ImageDraw.Draw(sheet)
    head, label, small = qa_font(26), qa_font(20), qa_font(16)
    draw.text((20, 11), f"{name}分件  /  {part:02}", font=head, fill="#2a3248")
    draw.text(
        (20, 49), "同一层，深浅两底。倍率为每单位原画的纹理像素。", font=small, fill="#475372"
    )
    for i, (item, path) in enumerate(rows):
        x = 10 + (i % n) * w
        y = 86 + (i // n) * h
        draw.rectangle((x, y, x + w - 11, y + h - 11), fill="white")
        draw.text((x + 12, y + 8), item["name"][:23], font=label, fill="#2b334a")
        note = "空层" if item["empty"] else " · ".join(item["notes"])
        draw.text((x + w - 21, y + 12), note, font=small, fill="#a1492c", anchor="ra")
        with Image.open(folder / path) as source:
            im = source.convert("RGBA")
        ratio = min(224 / im.width, 204 / im.height, 8)
        im = im.resize(tuple(max(1, round(k * ratio)) for k in im.size), Image.Resampling.LANCZOS)
        for j, colour in enumerate(("#e5e9ef", "#373949")):
            left = x + 8 + j * 241
            draw.rectangle((left, y + 44, left + 238, y + 262), fill=colour)
            sheet.paste(im, (left + (239 - im.width) // 2, y + 44 + (219 - im.height) // 2), im)
        size = " × ".join(str(k) for k in item["texture_px"])
        draw.text(
            (x + 12, y + 271),
            f"{size} px    {min(item['density']):.2f}×",
            font=small,
            fill="#485471",
        )
        source_note = {"enhanced": "局部超分", "kept_native": "保护原图"}.get(item["upscale"], "")
        draw.text((x + w - 21, y + 271), source_note, font=small, fill="#61518d", anchor="ra")
    sheet.save(new_file)


def inspect_cuts(manifest: Path, out: Path):
    """Return a small QA summary and registered artifacts. Never change the layers."""
    out.mkdir(parents=True, exist_ok=True)
    root = manifest.resolve().parent
    raw = manifest.read_bytes()
    layers = json.loads(raw)["layers"]
    sr_file = root / "portrait-detail.json"
    sr = json.loads(sr_file.read_bytes()).get("layers", {}) if sr_file.is_file() else {}
    output = {}
    records = []
    for group, kind, selector in _GROUPS:
        rows = []
        for layer in layers:
            if layer.get("reference") or not selector.intersection(layer.get("tags", [])):
                continue
            key = layer["image"]["path"]
            path = (root / key).resolve()
            if not path.is_relative_to(root):
                raise ValueError("分件贴图路径超出素材目录")
            with Image.open(path) as im:
                record = _inspect(im.convert("RGBA"), layer, sr)
            rows.append((record, key))
            records.append(record)
        for offset in range(0, len(rows), _PER_PAGE):
            number = offset // _PER_PAGE + 1
            file = out / f"cuts-{kind}-{number}.png"
            _board(root, group, rows[offset : offset + _PER_PAGE], number, file)
            output[group + "拆分检查" + (f" {number}" if number > 1 else "")] = file.name
    if not records:
        return {"status": "not_applicable"}, {}
    mouth = measure_mouth_backing(manifest)
    empty = [item["id"] for item in records if item["empty"]]
    summary = {
        "status": "review" if empty or mouth.get("status") == "review" else "measured",
        "layers": len(records),
        "empty": empty,
        "mouth": mouth.get("status"),
        "rear_hair": inspect_rear(layers, root),
        "notes": sum(bool(item["notes"]) for item in records),
    }
    details = {
        **summary,
        "layout_sha256": hashlib.sha256(raw).hexdigest(),
        "mouth_backing": mouth,
        "contact_registration": contact_history(root),
        "parts": records,
    }
    (out / "portrait-cuts.json").write_text(json.dumps(details, ensure_ascii=False, indent=2))
    output["面部与头发分件记录"] = "portrait-cuts.json"
    return summary, output
