"""Rest-pose raster reconstruction and compiler loss evidence."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

from kinurig.engine.models.schemas import LayoutManifest, QAReport
from kinurig.engine.packaging.psd_builder import visible_in_neutral_pose

from .split_fidelity import matte_errors


def qa_font(size):
    for font in (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(font, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _face_pair(layout, reference, restack, destination):
    faces = [
        l.rect for l in layout.layers if not l.reference and not l.variant and l.tags == ["face"]
    ]
    if not faces:
        return False
    rect = max(faces, key=lambda r: r.width * r.height)
    bounds = (
        max(0, int(rect.left - 0.36 * rect.width)),
        max(0, int(rect.top - 0.38 * rect.height)),
        min(reference.width, round(rect.left + 1.36 * rect.width)),
        min(reference.height, round(rect.top + 1.16 * rect.height)),
    )
    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        return False
    scale = min(2, 500 / (bounds[2] - bounds[0]), 580 / (bounds[3] - bounds[1]))
    w, h = (max(1, round(size * scale)) for size in (bounds[2] - bounds[0], bounds[3] - bounds[1]))
    sheet = Image.new("RGB", (w * 2, h + 35), "#292832")
    draw = ImageDraw.Draw(sheet)
    for i, (label, image) in enumerate((("确认原画", reference), ("中性分层重组", restack))):
        crop = image.crop(bounds).resize((w, h), Image.Resampling.LANCZOS)
        sheet.paste(crop, (w * i, 35), crop.getchannel("A"))
        draw.text((w * i + 11, 6), label, font=qa_font(17), fill="white")
    sheet.save(destination)
    return True


def _rgb(image):
    return np.asarray(
        Image.alpha_composite(Image.new("RGBA", image.size, (192, 192, 192, 255)), image).convert(
            "RGB"
        ),
        dtype=np.float32,
    )


def _score(original, restack, diff_heatmap_out=None):
    mask = (np.asarray(original.getchannel("A")) > 32) | (np.asarray(restack.getchannel("A")) > 32)
    if not mask.any():
        raise ValueError("前景为空，无法比较")
    delta = abs(_rgb(original) - _rgb(restack))
    mse = float(np.mean(delta[mask] ** 2))
    psnr = 10 * np.log10(255**2 / mse) if mse else float("inf")
    match = float((delta[mask].max(axis=1) <= 20).mean() * 100)
    if diff_heatmap_out:
        comparison = Image.new("RGB", (original.width * 3, original.height))
        for i, array in enumerate((_rgb(original), _rgb(restack), np.clip(delta * 4, 0, 255))):
            comparison.paste(Image.fromarray(array.astype("uint8")), (original.width * i, 0))
        comparison.thumbnail((2700, 1600))
        comparison.save(diff_heatmap_out)
    return float(psnr), match


def evaluate_restack_accuracy(
    original_rgba_path: Path, layer_paths: list[Path], diff_heatmap_out=None
):
    with Image.open(original_rgba_path) as im:
        original = im.convert("RGBA")
    result = Image.new("RGBA", original.size)
    for path in layer_paths:
        with Image.open(path) as layer:
            if layer.size != result.size:
                raise ValueError("全画布拆层尺寸不匹配")
            result.alpha_composite(layer.convert("RGBA"))
    return _score(original, result, diff_heatmap_out)


def _matte_fidelity(original, rebuilt):
    """Test the same foreground pixels under both desktop extremes, particularly sheer fabric."""
    a, b = original.getchannel("A"), rebuilt.getchannel("A")
    foreground = ImageChops.lighter(a, b).point(lambda level: 255 if level > 32 else 0)
    worst, alpha_error = matte_errors(original, rebuilt)
    histogram = worst.histogram(foreground)
    colors = sum(histogram)
    alpha = alpha_error.histogram(foreground)
    return {
        "foreground_pixels": colors,
        "both_backgrounds_match_pct": 100 * sum(histogram[:21]) / max(1, colors),
        "alpha_within_20_pct": 100 * sum(alpha[:21]) / max(1, colors),
    }


def _region(entry):
    tags = set(entry.tags)
    if tags & {"eye", "brow"}:
        return "eyes_and_brows"
    if "face" in tags:
        return "face_skin"
    if "mouth" in tags:
        return "mouth"
    if "hair" in tags:
        return "back_hair" if "back" in tags else "front_hair"
    if (entry.group or "").split("/")[-1] in {
        "SewnDetail",
        "DrapedCord",
        "PinnedAccessory",
        "SwingRibbon",
    } or "headwear" in tags:
        return "ornaments"
    return None


def audit_layout(manifest_path, root, min_fg_match_pct, *, pixel_evidence=None, face_pair=False):
    manifest = LayoutManifest.model_validate_json(manifest_path.read_text())
    size = (manifest.canvas.width, manifest.canvas.height)
    neutral, ref = Image.new("RGBA", size), None
    groups = {g.path: g for g in manifest.groups}
    plates = []
    for entry in manifest.layers:
        if not entry.reference and not visible_in_neutral_pose(entry):
            continue
        opacity = entry.opacity
        chain = (entry.group or "").split("/")
        for depth in range(len(chain)):
            group = groups.get("/".join(chain[: depth + 1]))
            if group:
                opacity *= group.opacity if group.visible else 0
        rect = entry.rect
        with Image.open(manifest_path.parent / entry.image.path) as im:
            part = im.convert("RGBA").resize(
                (max(1, round(rect.width)), max(1, round(rect.height))), Image.Resampling.LANCZOS
            )
        if entry.reference:
            if ref is None:
                ref = Image.new("RGBA", size)
                ref.alpha_composite(part, (round(rect.left), round(rect.top)))
        else:
            if opacity != 1:
                part.putalpha(
                    part.getchannel("A").point(lambda x, opacity=opacity: round(x * opacity))
                )
            xy = (round(rect.left), round(rect.top))
            neutral.alpha_composite(part, xy)
            plates.append((entry, xy, part.getchannel("A")))
    covered = Image.new("L", size)
    regions = {}
    occluded = []
    for entry, (x, y), alpha in reversed(plates):
        bounds = max(x, 0), max(y, 0), min(x + alpha.width, size[0]), min(y + alpha.height, size[1])
        if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
            if entry.id:
                occluded.append(entry.id)
            continue
        alpha = alpha.crop((bounds[0] - x, bounds[1] - y, bounds[2] - x, bounds[3] - y))
        exposed = ImageChops.multiply(alpha, ImageChops.invert(covered.crop(bounds)))
        if entry.id and exposed.getextrema()[1] <= 4:
            occluded.append(entry.id)
        region = _region(entry)
        if ref is not None and region:
            if region not in regions:
                regions[region] = Image.new("L", size)
            mask = regions[region]
            mask.paste(ImageChops.lighter(mask.crop(bounds), exposed), bounds)
        covered.paste(255, bounds, alpha)
    local_scores = {}
    if ref is not None:
        error = np.max(np.abs(_rgb(ref) - _rgb(neutral)), axis=2)
        if pixel_evidence is not None:
            pixel_evidence.update(reference=ref, error=error, masks=regions)
        for region, visible in regions.items():
            values = error[np.asarray(visible) > 32]
            if values.size:
                local_scores[region] = {
                    "visible_pixels": int(values.size),
                    "match_pct": float((values <= 20).mean() * 100),
                    "mean_max_channel_error": float(values.mean()),
                }
    upper_skin = None
    recovered = manifest_path.parent / "source-paint.json"
    if ref and recovered.is_file():
        proof = json.loads(recovered.read_bytes()).get("exposed_collarbones", {})
        markers = proof.get("visible_source_xy", [])
        if markers:
            x, y = np.asarray(markers, dtype=np.int64).T
            valid = (x >= 0) & (x < size[0]) & (y >= 0) & (y < size[1])
            x, y = x[valid], y[valid]
            matched = float((error[y, x] <= 24).mean()) if x.size else 0.0
            upper_skin = {
                "source_samples": int(x.size),
                "match_fraction": round(matched, 5),
                "channel_tolerance": 24,
                "required_fraction": 0.82,
                "status": "pass"
                if x.size >= min(24, len(markers)) and matched >= 0.82
                else "review",
            }
    qa = root / "qa"
    qa.mkdir(exist_ok=True)
    if face_pair and ref is not None:
        _face_pair(manifest, ref, neutral, qa / "approved-face.png")
    psnr, match = _score(ref, neutral, qa / "restack.png") if ref is not None else (None, None)
    files = sorted(
        p
        for dirname in (
            "01_editable_sources/cubism",
            "02_interactive_wallpaper",
            "03_video_wallpaper",
            "04_vtube_studio",
        )
        for p in (root / dirname).glob("*.report.json")
    )
    losses = []
    for path in files:
        data = json.loads(path.read_text())
        losses.extend(dict(x, target=data["target"]) for x in data["losses"])
    return {
        "restack_foreground_match_pct": match,
        "restack_matte": _matte_fidelity(ref, neutral) if ref is not None else None,
        "restack_psnr_db": psnr if psnr and np.isfinite(psnr) else None,
        "threshold_pct": min_fg_match_pct,
        "meets_restack_threshold": None if match is None else match >= min_fg_match_pct,
        "metric": "原图与中性重叠图在灰底上的 RGB 最大通道误差 ≤20 的像素比例。统计两者 alpha>32 的并集。",
        "export_losses": losses,
        "occluded_at_rest": occluded,
        "visible_region_match": local_scores,
        "exposed_collarbones": upper_skin,
        "region_metric": "每个区域仅统计中性叠图中可见贡献 alpha>32 的像素。灰底上最大 RGB 通道差 ≤20 算匹配。",
        "pose_review": "pending",
    }


def run_qa_gate(restack_fg_match_pct, export_losses, min_fg_match_pct=90):
    passed = restack_fg_match_pct is not None and restack_fg_match_pct >= min_fg_match_pct
    return QAReport(
        passed=passed, restack_fg_match_pct=restack_fg_match_pct, export_losses=export_losses
    )


def compare_revision(previous, candidate):
    """Compare the same visible material pixels on both versions, even after a Z-order correction."""
    import tempfile

    before, after = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for layout, store in [(previous, before), (candidate, after)]:
            audit_layout(layout, Path(tmp), 0, pixel_evidence=store)
    if not before or not after:
        return {"status": "not_measured", "regions": {}}
    a, b = before["reference"], after["reference"]
    edited = None
    if a.size != b.size or a.tobytes() != b.tobytes():
        from .art_revision import validate_redraw

        edited = validate_redraw(previous, candidate, a, b)
        if edited is None:
            return {"status": "different_reference", "regions": {}}
    rows = {}
    for group in before["masks"].keys() & after["masks"].keys():
        common = (np.asarray(before["masks"][group]) > 32) & (
            np.asarray(after["masks"][group]) > 32
        )
        if edited is not None:
            common &= ~edited
        if common.sum() >= 24:
            rows[group] = {
                "same_visible_pixels": int(common.sum()),
                "before_pct": float((before["error"][common] <= 20).mean() * 100),
                "after_pct": float((after["error"][common] <= 20).mean() * 100),
            }
    if edited is not None:
        rows["改画部位"] = {
            "source_pixels": int(edited.sum()),
            "before_pct": float((before["error"][edited] <= 20).mean() * 100),
            "after_pct": float((after["error"][edited] <= 20).mean() * 100),
        }
    return {"status": "localized_redraw" if edited is not None else "measured", "regions": rows}
