"""Register a model- or artist-drawn lower limb at its knee and retain the approved upper body."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from ..models.schemas import LayoutManifest
from ..packaging.layout_manifest import write_layout_manifest
from ..packaging.psd_builder import visible_in_neutral_pose
from .anatomy import split_ankle
from .cleanup import clean_alpha_haze


def _extent(plate):
    ys, xs = np.nonzero(plate[..., 3] > 80)
    if not xs.size:
        raise ValueError("腿部局部改画为空")
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def _sample_row(row, columns, offset, span):
    x = (columns[0] + offset * (columns[-1] - columns[0]) / span).astype(np.float32)[None]
    premul = row.astype(np.float32)
    premul[:, :3] *= premul[:, 3:] / 255
    return cv2.remap(premul[None], x, np.zeros_like(x), cv2.INTER_LINEAR)[0]


def register_leg_redraw(original, art, begins_at):
    """Align the thigh/upper-shin splice while retaining the artist's new ankle and sole."""
    _, t, _, b = _extent(original)
    l, dt, r, db = _extent(art)
    if not 0 <= begins_at < 0.70:
        raise ValueError("腿部改画起点须在脚踝上方，并与原腿包含可配准的一段皮肤")
    first = t + round(begins_at * (b - t))
    seam = max(t + round((b - t) * 0.34), first + round((b - t) * 0.012))
    blend_length = max(10, round((b - t) * 0.062))
    scale = (b - first) / (db - dt)
    donor = np.asarray(
        Image.fromarray(art[dt:db, l:r]).resize(
            (max(2, round((r - l) * scale)), b - first), Image.Resampling.LANCZOS
        )
    )
    # The global shift is determined at the retained joint, never at a newly rotated foot.
    offsets = []
    for y in range(seam, seam + blend_length, max(1, blend_length // 12)):
        plate_row = np.flatnonzero(original[y, :, 3] > 128)
        donor_row = np.flatnonzero(donor[y - first, :, 3] > 128)
        if len(plate_row) > 4 and len(donor_row) > 4:
            offsets.append((plate_row[0] + plate_row[-1] - donor_row[0] - donor_row[-1]) / 2)
    if not offsets:
        raise ValueError("腿部改画与原画缺少相连的膝部或小腿，不能注册")
    dx = round(np.median(offsets))
    height, width = original.shape[:2]
    mapped = Image.new("RGBA", (width, height))
    mapped.alpha_composite(Image.fromarray(donor), (dx, first))
    new = np.asarray(mapped)
    output = original.copy()
    output[seam:] = new[seam:]
    # Match both sides of the skin contour across the short transition. A straight
    # dissolve between offset silhouettes would leave doubled ink around the knee.
    for y in range(seam, min(b, seam + blend_length)):
        old_x = np.flatnonzero(original[y, :, 3] > 100)
        new_x = np.flatnonzero(new[y, :, 3] > 100)
        if min(len(old_x), len(new_x)) < 4:
            raise ValueError("膝部配准区的连续性不足")
        u = (y - seam) / blend_length
        u = u * u * (3 - 2 * u)
        left = (1 - u) * old_x[0] + u * new_x[0]
        right = (1 - u) * old_x[-1] + u * new_x[-1]
        offset = np.arange(width, dtype=np.float32) - left
        span = max(1, right - left)
        old_row = _sample_row(original[y], old_x, offset, span)
        new_row = _sample_row(new[y], new_x, offset, span)
        pixels = old_row * (1 - u) + new_row * u
        np.divide(pixels[:, :3] * 255, pixels[:, 3:], out=pixels[:, :3], where=pixels[:, 3:] > 0.01)
        output[y] = np.clip(np.rint(pixels), 0, 255)
    return output, int(seam)


def _pasted(layer, directory, size):
    rect = layer.rect
    with Image.open(directory / layer.image.path) as im:
        part = im.convert("RGBA").resize(
            (round(rect.width), round(rect.height)), Image.Resampling.LANCZOS
        )
    full = Image.new("RGBA", size)
    full.alpha_composite(part, (round(rect.left), round(rect.top)))
    return full


def _install(layer, rgba, directory):
    image = Image.fromarray(rgba)
    l, t, r, b = image.getbbox()
    cut = image.crop((l, t, r, b))
    path = directory / layer.image.path
    path.parent.mkdir(parents=True, exist_ok=True)
    cut.save(path)
    layer.image.width, layer.image.height = cut.size
    layer.rect.left, layer.rect.top, layer.rect.width, layer.rect.height = l, t, *cut.size


def apply_leg_art(layout_path, refinement):
    """Apply registered limb drawings and prepare an independently composited revision reference.

    Avatar-left/right inputs are the character's own sides. One cropped transparent drawing
    per leg is registered against the existing thigh. The original file is retained separately.
    """
    layout = LayoutManifest.model_validate_json(layout_path.read_bytes())
    folder = layout_path.parent
    size = (layout.canvas.width, layout.canvas.height)
    src = next(e for e in layout.layers if e.reference)
    reference = _pasted(src, folder, size)
    old_rgba = np.asarray(reference)
    base_ref = hashlib.sha256(old_rgba.tobytes()).hexdigest()
    spec = json.loads((refinement / "stance.json").read_text())
    if spec.get("source_rgba_sha256") != base_ref:
        raise ValueError("腿部改画对应的是不同原画，请使用相同版本")
    by = {e.id: e for e in layout.layers if e.id}
    new_whole = {}
    seams = {}
    old_whole = {}
    for key, first in spec["begins_at"].items():
        if key not in ("l", "r") or f"leg_{key}" not in by or f"foot_{key}" not in by:
            raise ValueError("姿态改画需要左右腿和足部的独立图层")
        leg = by[f"leg_{key}"]
        foot = by[f"foot_{key}"]
        full = _pasted(foot, folder, size)
        full.alpha_composite(_pasted(leg, folder, size))
        original = np.asarray(full)
        with Image.open(refinement / f"leg_{key}.png") as im:
            if im.width * im.height > 16_000_000:
                raise ValueError("局部腿部美术超过16MP")
            art = clean_alpha_haze(np.array(im.convert("RGBA")))
        new_whole[key], seams[key] = register_leg_redraw(original, art, first)
        old_whole[key] = original
    altered = np.zeros(old_rgba.shape[:2], bool)
    covered = np.zeros_like(altered)
    lower = Image.new("RGBA", size)
    # Reference uses the full new drawings before any ankle split, with independently
    # painted fabric behind or in front of each limb. Fully opaque overlying clothing keeps
    # its approved reference pixels, even within the leg rectangle.
    foot_or_leg = {f"{kind}_{s}" for s in new_whole for kind in ("foot", "leg")}
    for layer in layout.layers:
        if not visible_in_neutral_pose(layer):
            continue
        if layer.id in foot_or_leg:
            if layer.id.startswith("foot_"):
                continue
            key = layer.id[-1]
            new = new_whole[key]
            old = old_whole[key]
            seam = seams[key]
            paint = new[..., 3] > 0
            affected = np.any(new != old, axis=2) & (paint | (old[..., 3] > 0))
            affected[:seam] = False
            altered |= affected
            covered[affected] = False
            lower.alpha_composite(Image.fromarray(new))
        else:
            surface = _pasted(layer, folder, size)
            lower.alpha_composite(surface)
            # A later moving limb can uncover or cover this region anew.
            covered |= np.asarray(surface.getchannel("A")) >= 252
    # Only copy pixels whose leg source actually changed. All upper-body/reference
    # imperfections remain real input for the QA measurement.
    changed_area = (cv2.dilate(altered.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~covered
    revised = old_rgba.copy()
    revised[changed_area] = np.asarray(lower)[changed_area]
    delta = np.any(revised != old_rgba, axis=2)
    if not delta.any():
        raise ValueError("腿部局部重绘没带来可见更改")
    mask = Image.fromarray(delta.astype(np.uint8) * 255)
    report = {
        "reason": "neutral_leg_pose",
        "source_rgba_sha256": base_ref,
        "revised_rgba_sha256": hashlib.sha256(revised.tobytes()).hexdigest(),
        "changed_pixels": int(delta.sum()),
        "changed_bbox": list(mask.getbbox()),
        "mask": "art-revision-mask.png",
        "source_reference": "reference-before.png",
        "revised_reference": src.image.path,
        "changed_layers": [f"{part}_{s}" for s in new_whole for part in ("leg", "foot")],
        "canvas": {"width": size[0], "height": size[1]},
        "splice_y": seams,
        "source": "artist_redraw",
    }
    # Finish registration, contour checks and PNG encoding before installing any files.
    # Replacing paths also protects assets hard-linked from an approved revision.
    with TemporaryDirectory(dir=folder) as tmp:
        staged = Path(tmp)
        paths = []
        for side, full in new_whole.items():
            shaft, foot = split_ankle(full)
            if foot is None:
                raise ValueError("新画的脚踝形状不连续，未安装候选")
            for key, pixels in [(f"leg_{side}", shaft), (f"foot_{side}", foot)]:
                _install(by[key], pixels, staged)
                paths.append(by[key].image.path)
        reference.save(staged / "reference-before.png")
        mask.save(staged / "art-revision-mask.png")
        (staged / "art-revision.json").write_text(json.dumps(report, indent=2))
        Image.fromarray(revised).save(staged / src.image.path)
        write_layout_manifest(layout, staged / layout_path.name)
        paths.extend(
            [
                "reference-before.png",
                "art-revision-mask.png",
                "art-revision.json",
                src.image.path,
                layout_path.name,
            ]
        )
        for relative in paths:
            (staged / relative).replace(folder / relative)
    return report
