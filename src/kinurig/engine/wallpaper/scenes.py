"""Scene manifest and optional image/video generation, separate from the character rig."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

import cv2
import httpx
import numpy as np
from PIL import Image

from ..models.schemas import SceneLayer

DEFAULT_COLOR = "#0d1018"


def _plane_match(reference, plates):
    preview = reference.convert("RGB")
    preview.thumbnail((768, 768), Image.Resampling.LANCZOS)
    stacked = Image.new("RGBA", preview.size)
    for plane in plates:
        stacked.alpha_composite(plane.resize(preview.size, Image.Resampling.LANCZOS))
    source = np.asarray(preview)
    result = np.asarray(stacked.convert("RGB"))
    delta = np.abs(result.astype(np.int16) - source).max(axis=2)
    edges = [cv2.Canny(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), 40, 100) for x in (source, result)]
    edge_scores = []
    for a, b in ((edges[0], edges[1]), (edges[1], edges[0])):
        if np.count_nonzero(a):
            near = cv2.dilate(b, np.ones((5, 5), np.uint8))
            edge_scores.append(float(np.mean(near[a > 0] != 0)))
    return float(np.mean(delta <= 32)), min(edge_scores, default=0.0)


def _restore_visible_scenery(reference, plates):
    """Restore source colour only where one generated plane clearly owns the visible surface.

    The original artwork never gets copied underneath a foreground prop. Those areas retain
    the generated clean plate when parallax uncovers them.
    """
    resized = [plate.resize(reference.size, Image.Resampling.LANCZOS) for plate in plates]
    for y in range(0, reference.height, 120):
        area = (0, y, reference.width, min(y + 120, reference.height))
        target = np.asarray(reference.crop(area).convert("RGB")).astype(np.float32)
        rows = [np.array(plate.crop(area)) for plate in resized]
        transmission = np.ones(target.shape[:2], np.float32)
        weights = []
        composite = np.zeros_like(target)
        for row in reversed(rows):
            alpha = row[..., 3].astype(np.float32) / 255
            contribution = alpha * transmission
            weights.insert(0, contribution)
            composite += row[..., :3] * contribution[..., None]
            transmission *= 1 - alpha
        delta = target - composite
        for plane, row, weight in zip(resized, rows, weights, strict=True):
            # A strong owner receives the source brushwork; soft overlapping edges keep
            # the generated transition to avoid putting silhouettes onto a second plane.
            correction = np.clip((weight - 0.68) / 0.23, 0, 1) / np.maximum(0.68, weight)
            row[..., :3] = np.rint(np.clip(row[..., :3] + delta * correction[..., None], 0, 255))
            plane.paste(Image.fromarray(row), area[:2])
    return resized


def load_scene(folder):
    manifest = folder / "scene.json"
    if not manifest.exists():
        backdrop = folder / "background.png"
        return (
            [SceneLayer(name="背景", path=str(backdrop), depth=-1)] if backdrop.exists() else [],
            DEFAULT_COLOR,
            False,
        )
    data = json.loads(manifest.read_text())
    if not isinstance(data, dict) or not isinstance(data.get("layers"), list):
        raise TypeError("scene.json 需要 layers 数组")
    color = data.get("base_color", DEFAULT_COLOR)
    if not isinstance(color, str) or not re.fullmatch(r"#[a-fA-F0-9]{6}", color):
        raise ValueError("base_color 必须为 #RRGGBB")
    layers = []
    for row in data["layers"]:
        plane = SceneLayer.model_validate(row)
        src = (folder / plane.path).resolve()
        if (
            not src.is_relative_to(folder.resolve())
            or not src.is_file()
            or Path(plane.path).is_absolute()
        ):
            raise ValueError("场景路径必须位于 scene_layers，且文件存在")
        suffixes = (
            {".mp4", ".webm", ".mov"}
            if plane.kind == "loop_video"
            else {".png", ".jpg", ".jpeg", ".webp"}
        )
        if src.suffix.lower() not in suffixes:
            raise ValueError(f"不支持的场景媒体类型：{plane.name}")
        layers.append(plane.model_copy(update={"path": str(src)}))
    return sorted(layers, key=lambda layer: layer.depth), color, data.get("particles") is True


async def register_scene_planes(cfg, root, original):
    from ..providers import provider_for

    work = root / "work/generation/scene-planes"
    work.parent.mkdir(parents=True, exist_ok=True)
    if not work.exists():
        with tempfile.TemporaryDirectory(dir=work.parent) as temporary:
            dest = Path(temporary) / "pass"
            dest.mkdir()
            parts = await provider_for(cfg, work.parent / "usage").decompose_layers(
                original,
                [
                    "The opaque far scene with occluded areas completed. No middle or foreground objects.",
                    "Mid-distance scenery only, registered RGBA, surrounding pixels transparent.",
                    "Isolated foreground framing details only, registered RGBA. Empty transparent layer if absent.",
                ],
                dest,
                "plane",
                optional_indices=(1, 2),
            )
            (dest / "usage.json").write_text(
                json.dumps([a.cost.model_dump() for a in parts if a.cost])
            )
            dest.rename(work)
    folder = original.parent
    depths = [-1, -0.5, 0.7]
    names = ["远景", "中景", "前景"]
    generated, plates = [], []
    with Image.open(original) as ref:
        for i in range(3):
            src = work / f"plane{i}.png"
            with Image.open(src) as plane:
                rgba = plane.convert("RGBA")
                if i and not rgba.getchannel("A").getbbox():
                    continue
                plates.append(rgba)
            generated.append(
                {
                    "name": names[i],
                    "path": f"plane{i}.png",
                    "depth": depths[i],
                    "parallax_strength": [5, 12, 22][i],
                }
            )
        raw, edges = _plane_match(ref, plates)
        matching = raw
        restored = False
        if raw < 0.96 and edges >= 0.60 and len(plates) >= 2:
            plates = _restore_visible_scenery(ref, plates)
            matching, _ = _plane_match(ref, plates)
            restored = True
        if matching < 0.85 or len(generated) < 2:
            generated = [{"name": "背景", "path": original.name, "depth": -1}]
        else:
            for row, plane in zip(generated, plates, strict=True):
                with tempfile.NamedTemporaryFile(dir=folder, suffix=".png", delete=False) as f:
                    plane.save(f, format="PNG")
                os.replace(f.name, folder / row["path"])
    measurement = {
        "fraction_within_32": matching,
        "raw_fraction_within_32": raw,
        "edge_alignment": edges,
        "restored_exposed_paint": restored,
        "used_planes": len(generated),
    }
    (work / "restack.json").write_text(json.dumps(measurement))
    return generated, measurement


async def prepare_scene(cfg, root):
    folder = root / "scene_layers"
    manifest = folder / "scene.json"
    layers, color, particles = load_scene(folder)
    if manifest.exists() or not layers or cfg.routing.scene_background_mode == "none":
        return layers, color, particles
    original = Path(layers[0].path)
    registration = None
    if cfg.routing.scene_background_mode == "nb3_parallax":
        try:
            generated, registration = await register_scene_planes(cfg, root, original)
        except (httpx.HTTPError, ValueError) as error:
            # The original usable scene survives a failed optional depth decomposition.
            generated = [{"name": "背景", "path": original.name, "depth": -1}]
            reason = "服务未通过拆层校验" if isinstance(error, ValueError) else "场景拆层服务未响应"
            if isinstance(error, httpx.HTTPStatusError):
                reason = f"场景拆层服务返回 HTTP {error.response.status_code}"
            registration = {"used_planes": 1, "status": "original_background", "reason": reason}
    else:
        return layers, color, particles
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False) as tmp:
        json.dump(
            {"layers": generated, "base_color": color, "registration": registration},
            tmp,
            ensure_ascii=False,
            indent=2,
        )
    os.replace(tmp.name, manifest)
    return load_scene(folder)


async def scene_audio(cfg, folder):
    manifest = folder / "scene.json"
    if not manifest.is_file():
        return None
    data = json.loads(manifest.read_text())
    name = data.get("audio")
    if not name:
        return None
    path = (folder / name).resolve()
    if (
        Path(name).is_absolute()
        or not path.is_relative_to(folder.resolve())
        or not path.is_file()
        or path.suffix.lower() not in {".wav", ".m4a", ".mp3", ".flac", ".ogg"}
    ):
        raise ValueError("audio 必须指向 scene_layers 中的音频")
    return path
