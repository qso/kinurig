"""Register independently drawn backing plates under identified foreground layers."""

import hashlib
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..qa.visual_qa import audit_layout, compare_revision


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _fingerprint(path):
    with Image.open(path) as im:
        return _digest(im.convert("RGBA").tobytes())


def register_backings(layout: Path, draft: Path, out: Path):
    """Freeze a reviewed list of overlaps against the original art and clean plates."""
    from ..packaging.layout_manifest import validate_layout_manifest_on_disk

    if draft.parent.resolve() != out.parent.resolve() or out.exists():
        raise ValueError("登记文件需放在草稿旁边，且不能覆盖已有文件")
    manifest, errors = validate_layout_manifest_on_disk(layout)
    if errors:
        raise ValueError("\n".join(errors))
    spec = json.loads(draft.read_bytes())
    if not spec.get("rules") or not spec.get("plates"):
        raise ValueError("请提供底画和前后关系")
    if "layout_sha256" in spec or "rgba_sha256" in spec:
        raise ValueError("请使用已复核的草稿登记，不要更新旧方案的指纹")
    rows = {e.id: e for e in manifest.layers if e.id and not e.reference}
    size = [manifest.canvas.width, manifest.canvas.height]
    keys = {r["target"] for r in [*spec["rules"], *spec.get("traces", [])]}
    keys.update(k for r in spec["rules"] for k in r["behind"])
    if keys - rows.keys():
        raise ValueError(f"分层中找不到 {sorted(keys - rows.keys())}")
    for info in spec["plates"].values():
        file = (draft.parent / info["path"]).resolve()
        if not file.is_relative_to(draft.parent.resolve()) or not file.is_file():
            raise ValueError("底画须位于草稿文件夹内")
        info["sha256"] = _digest(file.read_bytes())
        info.setdefault("rect", [0, 0, *size])
    if spec.get("traces"):
        ref = next((e for e in manifest.layers if e.reference), None)
        if ref:
            spec["reference_rgba_sha256"] = _fingerprint(layout.parent / ref.image.path)
    spec.update(
        format="live2d-backing-plates-v1",
        layout_sha256=_digest(layout.read_bytes()),
        rgba_sha256={k: _fingerprint(layout.parent / rows[k].image.path) for k in sorted(keys)},
    )
    with out.open("x", encoding="utf8") as stream:
        json.dump(spec, stream, ensure_ascii=False, indent=2)
    return spec


def _rect(layer):
    return tuple(layer["rect"][k] for k in ("left", "top", "width", "height"))


def _registration(manifest, keys):
    """Registration includes both sides of an overlap, independent of asset filenames."""
    return {
        "canvas": manifest["canvas"],
        "layers": [
            {k: layer.get(k) for k in ("id", "rect", "group", "tags", "visible", "opacity")}
            for layer in manifest["layers"]
            if layer.get("id") in keys
        ],
    }


def _project(source, rect, target, mirror=False):
    """Read into target *native* pixels. Never resize the high-density parent."""
    x, y, w, h = _rect(target)
    tw, th = target["image"]["width"], target["image"]["height"]
    a, b, sw, sh = rect
    if not np.isfinite(rect).all() or min(sw, sh) <= 0:
        raise ValueError("底画注册区域无效")
    if mirror:
        source = source.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    sx, sy = source.width / sw, source.height / sh
    return np.asarray(
        source.transform(
            (tw, th),
            Image.Transform.AFFINE,
            (w / tw * sx, 0, (x - a) * sx, 0, h / th * sy, (y - b) * sy),
            resample=Image.Resampling.BICUBIC,
        )
    )


def _footprint(front, target, folder, padding, envelope=False):
    with Image.open(folder / front["image"]["path"]) as im:
        alpha = _project(im.convert("RGBA").getchannel("A"), _rect(front), target)
    if envelope and (alpha > 64).any():
        points = cv2.findNonZero(np.uint8(alpha > 64))
        alpha = cv2.fillConvexPoly(alpha.copy(), cv2.convexHull(points), 255)
    if not 0 <= padding <= 32:
        raise ValueError("补画外扩需在 0 至 32 个目标像素之间")
    if padding:
        dist = cv2.distanceTransform(np.uint8(alpha < 96), cv2.DIST_L2, 5)
        return np.maximum(alpha / 255, np.clip(1 - dist / (padding + 1), 0, 1))
    return np.clip((alpha.astype(float) - 128) / 120, 0, 1)


def _trace(item, layers, folder, reference, size):
    """Transfer a reviewed visible contour to its owner, or trim a contaminated matte."""
    row = layers[item["target"]]
    points = np.asarray(item["polygon"], dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or len(points) < 3
        or not np.all((points >= 0) & (points <= 1))
    ):
        raise ValueError("需要整图归一化轮廓")
    points = points * size
    file = folder / row["image"]["path"]
    if item["mode"] == "lift":
        if reference is None or reference.size != size:
            raise ValueError("提取前景需要全尺寸原画")
        l, t = np.floor(points.min(0)).astype(int)
        r, b = np.ceil(points.max(0)).astype(int)
        if r <= l or b <= t or (r - l) * (b - t) > 16_000_000:
            raise ValueError("前景轮廓尺寸无效")
        image = reference.crop((l, t, r, b))
        row["rect"].update(left=int(l), top=int(t), width=image.width, height=image.height)
        row["image"].update(width=image.width, height=image.height)
    elif item["mode"] == "trim":
        with Image.open(file) as source:
            image = source.convert("RGBA")
    else:
        raise ValueError("未知轮廓操作")
    x, y, w, h = _rect(row)
    points = (points - [x, y]) * image.size / [w, h]
    mask = np.zeros((image.height, image.width), np.uint8)
    cv2.fillPoly(mask, [np.rint(points * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
    image.putalpha(Image.fromarray(np.minimum(np.asarray(image.getchannel("A")), mask)))
    image.paste((0, 0, 0, 0), mask=image.getchannel("A").point(lambda v: 255 if not v else 0))
    if not image.getbbox():
        raise ValueError("轮廓未覆盖前景")
    image.save(file)


def _register(rule, layers, plates, folder):
    target = layers[rule["target"]]
    names = rule.get("behind", [])
    if not names:
        raise ValueError("请标明会移开的前景")
    weight = None
    for name in names:
        if layers[name]["index"] <= target["index"]:
            raise ValueError(f"{name} 必须在 {rule['target']} 的前面")
        region = _footprint(
            layers[name], target, folder, rule.get("margin", 0), rule.get("envelope", False)
        )
        if region.max() == 0:
            raise ValueError(f"{name} 与 {rule['target']} 没有交叠")
        weight = region if weight is None else np.maximum(weight, region)

    path = folder / target["image"]["path"]
    with Image.open(path) as im:
        before = np.array(im.convert("RGBA"))
    # A split can leave a hole that is wider than the current occluder. The
    # reviewer can mark the missing continuation on this plate's native grid.
    for seam in rule.get("seams", []):
        pts = np.asarray(seam, dtype=float)
        if (
            pts.ndim != 2
            or pts.shape[1] != 2
            or len(pts) < 3
            or not np.all((pts >= 0) & (pts <= 1))
        ):
            raise ValueError("补画接缝需要底层归一化轮廓")
        mask = np.zeros(weight.shape, np.uint8)
        cv2.fillPoly(mask, [np.rint(pts * weight.shape[::-1]).astype(np.int32)], 1)
        if not (mask & (weight > 0)).any():
            raise ValueError("接缝必须连接到遮挡边缘")
        weight = np.maximum(weight, mask)
    donor, rect, mirror = plates[rule["plate"]]
    samples = _project(donor, rect, target, mirror)
    support = samples[..., 3].astype(float) / 255
    area = (before[..., 3] > 0) & (weight > 0)
    underlap = rule.get("underlap", False)
    if underlap:
        area |= (weight >= 0.99) & (support > 0.75)
    missing = area & (support < 0.4)
    # A projecting bow or dangling loop may have air behind it. Allow the artist
    # to contract the matte explicitly, never infer a hole from an incomplete pass.
    trim = rule.get("silhouette", False)
    if not isinstance(trim, bool) or not isinstance(underlap, bool) or (underlap and trim):
        raise ValueError("轮廓收缩和延展需要分别指定")
    if not area.any() or not (area & (support > 0.75)).any():
        raise ValueError(f"{rule['target']} 底画没有可靠的交叠像素")
    mix = (weight * np.clip((support - 0.36) / 0.5, 0, 1) * area)[..., None]
    result = before.copy()
    color = samples[..., :3].astype(float)
    if radius := rule.get("match_tone"):
        if not 1 <= radius <= 32:
            raise ValueError("底画色调参考半径应在 1 到 32 之间")
        # Match only the low-frequency light on the receiving surface.
        # Never import lines or high-frequency marks from the flattened painting.
        valid = np.float32((before[..., 3] > 200) & (support > 0.75))
        diff = (before[..., :3] - color) * valid[..., None]
        light = cv2.GaussianBlur(diff, (0, 0), radius)
        strength = cv2.GaussianBlur(valid, (0, 0), radius)
        color += np.clip(light / np.maximum(strength[..., None], 0.2), -45, 45)
    result[..., :3] = np.rint(before[..., :3] * (1 - mix) + np.clip(color, 0, 255) * mix)
    if underlap:
        core = area & (weight >= 0.99)
        result[core, 3] = np.maximum(result[core, 3], samples[core, 3])
    if trim:
        alpha = before[..., 3]
        result[..., 3] = np.rint(
            alpha - weight * np.maximum(0, alpha.astype(float) - 255 * support)
        )
        result[area & (result[..., 3] == 0)] = 0
    delta = np.abs(result.astype(np.int16) - before).max(2)
    changed = (delta > 0) & area
    if not changed.any() or not (result[..., 3] > 32).any():
        raise ValueError(f"底画未生效或清空了整层 {rule['target']}")
    Image.fromarray(result).save(path)
    return dict(
        rule,
        overlap=int(area.sum()),
        low_support=int(missing.sum()),
        changed=int(changed.sum()),
        changed_over_20=int(((delta > 20) & area).sum()),
        reduced_alpha=int((result[..., 3] < before[..., 3]).sum()),
        extended_alpha=int((result[..., 3] > before[..., 3]).sum()),
    )


def apply_backings(layout: Path, plan: Path, out: Path, *, min_match=None):
    """Stage an editable revision, with provenance and an independent neutral check."""
    from ..pipeline import import_layout, write_json

    if out.exists():
        raise ValueError("输出目录已存在")
    spec = json.loads(plan.read_bytes())
    if spec.get("format") != "live2d-backing-plates-v1" or not spec.get("rules"):
        raise ValueError("缺少底画方案和前后关系")
    if _digest(layout.read_bytes()) != spec["layout_sha256"]:
        raise ValueError("分层位置或顺序已变，请重新注册底画")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        draft = Path(td) / "source"
        dest = import_layout(layout, draft)
        data = json.loads(dest.read_bytes())
        layers = {
            row["id"]: row
            for i, row in enumerate(data["layers"])
            if row.get("id") and not row.get("reference")
        }
        for i, row in enumerate(layers.values()):
            row["index"] = i
        traces = spec.get("traces", [])
        affected = {r["target"] for r in [*spec["rules"], *traces]}
        required = affected | {k for r in spec["rules"] for k in r["behind"]}
        if any(
            t["mode"] == "lift"
            and t["target"] not in {k for r in spec["rules"] for k in r["behind"]}
            for t in traces
        ):
            raise ValueError("提取前景需要同时指定它下方的底画")
        for key in required:
            if key not in layers or layers[key].get("variant"):
                raise ValueError(f"缺少常态图层 {key}")
            if _fingerprint(draft / layers[key]["image"]["path"]) != spec["rgba_sha256"][key]:
                raise ValueError(f"图层已变化，请重新注册 {key}")
        plates = {}
        for key, info in spec["plates"].items():
            path = (plan.parent / info["path"]).resolve()
            if not path.is_relative_to(plan.parent.resolve()) or not path.is_file():
                raise ValueError("底画须位于方案文件夹内")
            if _digest(path.read_bytes()) != info["sha256"]:
                raise ValueError(f"底画已更换 {key}")
            with Image.open(path) as im:
                if im.width * im.height > 16_000_000 or im.format != "PNG":
                    raise ValueError("需要不超过 16 MP 的 PNG 底画")
                plates[key] = im.convert("RGBA"), info["rect"], info.get("mirror", False)
        if traces:
            size = data["canvas"]["width"], data["canvas"]["height"]
            ref = next((e for e in data["layers"] if e.get("reference")), None)
            reference = None
            if ref and _rect(ref) == (0, 0, *size):
                with Image.open(draft / ref["image"]["path"]) as im:
                    reference = im.convert("RGBA")
                if _digest(reference.tobytes()) != spec["reference_rgba_sha256"]:
                    raise ValueError("原画已变，需复核轮廓")
            for item in traces:
                _trace(item, layers, draft, reference, size)
        results = [_register(rule, layers, plates, draft) for rule in spec["rules"]]
        for row in layers.values():
            del row["index"]
        write_json(dest, data)
        proof = {
            "format": spec["format"],
            "base_manifest_sha256": spec["layout_sha256"],
            "base_rgba_sha256": {k: spec["rgba_sha256"][k] for k in sorted(required)},
            "registration": _registration(data, required),
            "plates": spec["plates"],
            "traces": traces,
            "rules": results,
            "published_layout_rgba_sha256": {
                k: _fingerprint(draft / layers[k]["image"]["path"]) for k in sorted(required)
            },
            "neutral": compare_revision(layout, dest),
        }
        if proof["neutral"]["status"] != "measured":
            raise ValueError("需要同源参考图检查中性姿态")
        original, result = (audit_layout(p, Path(td), 0) for p in (layout, dest))
        before, after = (r["restack_foreground_match_pct"] for r in (original, result))
        matte, revised = (
            r["restack_matte"]["both_backgrounds_match_pct"] for r in (original, result)
        )
        proof.update(
            before_pct=before,
            after_pct=after,
            before_matte_pct=matte,
            after_matte_pct=revised,
            min_match=min_match,
        )
        review = after < before - 0.5 or any(
            r["before_pct"] - r["after_pct"] > 2 for r in proof["neutral"]["regions"].values()
        )
        if revised < matte - 0.5 or (min_match is not None and min(after, revised) < min_match):
            review = True
        proof["status"] = "review" if review else "pass"
        write_json(draft / "backing-plates.json", proof)
        draft.rename(out)
        return proof


def verify_backings(layout, previous=None):
    from ..packaging.layout_manifest import validate_layout_manifest_on_disk

    manifest, errors = validate_layout_manifest_on_disk(layout)
    if errors:
        raise ValueError("\n".join(errors))
    report = json.loads((layout.parent / "backing-plates.json").read_bytes())
    if report.get("status") != "pass" or report.get("format") != "live2d-backing-plates-v1":
        raise ValueError("补画重组尚待复核")
    targets = {r["target"] for r in [*report["rules"], *report.get("traces", [])]}
    targets.update(name for rule in report["rules"] for name in rule["behind"])
    expected = report["published_layout_rgba_sha256"]
    rows = {e.id: e for e in manifest.layers if e.id and not e.reference}
    if not targets or targets != set(expected):
        raise ValueError("底画登记清单不完整")
    if _registration(json.loads(layout.read_bytes()), targets) != report["registration"]:
        raise ValueError("底画坐标或绘制顺序已变更")
    if previous:
        prior = previous.with_name("backing-plates.json")
        if not prior.exists() or json.loads(prior.read_bytes()) != report:
            if _digest(previous.read_bytes()) != report["base_manifest_sha256"]:
                raise ValueError("底画对应的源工程已变更")
            for layer in json.loads(previous.read_bytes())["layers"]:
                key = layer.get("id")
                if (
                    key in targets
                    and _fingerprint(previous.parent / layer["image"]["path"])
                    != report["base_rgba_sha256"][key]
                ):
                    raise ValueError(f"原始图层已变化 {key}")
    for name, digest in expected.items():
        if name not in rows or _fingerprint(layout.parent / rows[name].image.path) != digest:
            raise ValueError(f"底画像素已变更 {name}")
    return report
