"""Check local redraw provenance against both actual canvases and declared drawable coverage."""

import hashlib
import json

import numpy as np
from PIL import Image, ImageChops, ImageFilter

from ..models.schemas import LayoutManifest


def copy_art_proof(source, destination, canvas_size):
    note = source / "art-revision.json"
    if not note.is_file():
        return
    proof = json.loads(note.read_bytes())
    if (
        proof.get("source_reference") != "reference-before.png"
        or proof.get("mask") != "art-revision-mask.png"
    ):
        raise ValueError("局部改画需要原基准和精确改动画素掩码")
    for name, mode in [("reference-before.png", "RGBA"), ("art-revision-mask.png", "L")]:
        path = (source / name).resolve()
        if path.parent != source.resolve():
            raise ValueError("局部改画证据必须在分层目录内")
        with Image.open(path) as im:
            if im.size != canvas_size:
                raise ValueError("局部改画证据画布与角色画布不匹配")
            im.convert(mode).save(destination / name)
    proof["revised_reference"] = "original.png"
    (destination / note.name).write_text(json.dumps(proof, ensure_ascii=False, indent=2))


def validate_redraw(previous, candidate, a, b):
    """Return verified changed pixels; reject self-declared replacement of an entire reference."""
    note = candidate.parent / "art-revision.json"
    if not note.is_file() or a.size != b.size:
        return None
    proof = json.loads(note.read_bytes())
    if (proof.get("source_reference"), proof.get("mask")) != (
        "reference-before.png",
        "art-revision-mask.png",
    ):
        raise ValueError("局部改画证据文件名不一致")
    with Image.open(candidate.parent / "reference-before.png") as src:
        if src.size != a.size or src.convert("RGBA").tobytes() != a.tobytes():
            raise ValueError("局部改画使用的底稿与当前角色不一致")
    for image, key in [(a, "source_rgba_sha256"), (b, "revised_rgba_sha256")]:
        if hashlib.sha256(image.tobytes()).hexdigest() != proof.get(key):
            raise ValueError("局部改画的画面指纹不一致")
    delta = np.any(np.asarray(a) != np.asarray(b), axis=2)
    with Image.open(candidate.parent / "art-revision-mask.png") as mask:
        if (
            mask.size != a.size
            or not np.array_equal(delta, np.asarray(mask.convert("L")) > 0)
            or list(mask.getbbox() or ()) != proof.get("changed_bbox")
            or int(delta.sum()) != proof.get("changed_pixels")
        ):
            raise ValueError("局部改画的差异像素、范围或计数不一致")
    ids = set(proof.get("changed_layers", []))
    coverage = Image.new("L", a.size)
    for path in [previous, candidate]:
        manifest = LayoutManifest.model_validate_json(path.read_bytes())
        target = [layer for layer in manifest.layers if not layer.reference and layer.id in ids]
        if not ids or ids != {layer.id for layer in target}:
            raise ValueError("局部改画没有对应的新旧角色部件")
        for layer in target:
            rect = layer.rect
            with Image.open(path.parent / layer.image.path) as image:
                alpha = (
                    image.convert("RGBA")
                    .getchannel("A")
                    .resize(
                        (max(1, round(rect.width)), max(1, round(rect.height))),
                        Image.Resampling.LANCZOS,
                    )
                )
            plane = Image.new("L", a.size)
            plane.paste(alpha, (round(rect.left), round(rect.top)))
            coverage = ImageChops.lighter(coverage, plane)
    if (delta & (np.asarray(coverage.filter(ImageFilter.MaxFilter(5))) == 0)).any():
        raise ValueError("局部改画越出声明部件的像素范围")
    return delta


def render_redraw(source, target):
    """Show both entire poses and the edited region at the same crop and scale."""
    from PIL import ImageDraw

    proof = json.loads((source / "art-revision.json").read_bytes())
    frames = []
    for name in ("reference-before.png", "original.png"):
        with Image.open(source / name) as img:
            image = img.convert("RGBA")
            full = image.copy()
            full.thumbnail((370, 625), Image.Resampling.LANCZOS)
            crop = image.crop(proof["changed_bbox"])
            crop.thumbnail((320, 625), Image.Resampling.LANCZOS)
            frames.append((full, crop))
    board = Image.new("RGB", (1380, 665), (30, 32, 40))
    paint = ImageDraw.Draw(board)
    for i, (full, crop) in enumerate(frames):
        x = i * 690
        board.paste(full, (x + (370 - full.width) // 2, 32 + (625 - full.height) // 2), full)
        board.paste(crop, (x + 370 + (320 - crop.width) // 2, 32 + (625 - crop.height) // 2), crop)
        paint.text((x + 20, 8), "Original" if i == 0 else "Revised", fill="white")
    board.save(target)


def retain_art_inputs(source, work):
    """Keep reproducible artist/model inputs and their receipts in the new revision's work cache."""
    import re
    from pathlib import Path
    from tempfile import NamedTemporaryFile

    from ..models.schemas import ArtifactCost
    from ..pipeline import write_json

    incoming = source / "art_refinements"
    if not incoming.is_dir():
        return
    target = work / "art_refinements"
    for name in ("neck.png", "stance/leg_l.png", "stance/leg_r.png", "stance/stance.json"):
        src = incoming / name
        if not src.is_file():
            continue
        if not src.resolve().is_relative_to(source.resolve()):
            raise ValueError("局部美术输入必须位于分层任务包内")
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix == ".json":
            write_json(dest, json.loads(src.read_bytes()))
            continue
        with Image.open(src) as image:
            if image.width * image.height > 16_000_000:
                raise ValueError("局部美术输入超过角色像素上限")
            with NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
                image.convert("RGBA").save(temp, format="PNG")
            Path(temp.name).replace(dest)
    for item in (incoming / "usage").glob("*.json"):
        if not item.resolve().is_relative_to(source.resolve()):
            raise ValueError("模型回执超出任务包目录")
        receipt = ArtifactCost.model_validate_json(item.read_bytes())
        if not receipt.request_id or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", receipt.request_id):
            raise ValueError("局部美术回执缺少有效的请求编号")
        dest = work / "usage" / (receipt.request_id + ".json")
        record = receipt.model_dump()
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and ArtifactCost.model_validate_json(dest.read_bytes()) != receipt:
            raise ValueError("同一美术请求存在不同计费回执")
        write_json(dest, record)
