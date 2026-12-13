"""Spend texture resolution on the face without scaling the body or changing rig units."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from ._sr_worker import SHA256

CACHE = Path.home() / ".cache/kinurig"
WEIGHTS = "realesr-animevideov3.pth"


def weights_path():
    return Path(os.environ.get("KINURIG_SR_WEIGHTS") or CACHE / WEIGHTS).expanduser()


def _worker():
    supplied = os.environ.get("KINURIG_SR_PYTHON")
    if supplied:
        return Path(supplied)
    if importlib.util.find_spec("torch"):
        return Path(sys.executable)
    return CACHE / "sr-venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _eligible(row):
    if row.get("reference") or row.get("variant") or not row.get("visible", True):
        return False
    tags = set(row.get("tags", []))
    if not (
        tags & {"face", "ear", "nose", "headwear", "eye", "brow", "mouth"}
        or {"hair", "front"} <= tags
    ):
        return False
    image, rect = row["image"], row["rect"]
    # A dense native crop is preferable to any inferred detail. Never
    # sharpen it a second time or expand an entire full-body painting.
    return (
        min(image["width"], image["height"]) >= 8
        and max(image["width"], image["height"]) <= 360
        and max(image[d] / max(1, rect[d]) for d in ("width", "height")) < 1.5
    )


def _tile(rgba, pad):
    mask = rgba[..., 3]
    # Do not present transparent black to a colour model as a contour.
    core = mask >= max(1, min(180, int(mask.max()) // 2))
    nearest = distance_transform_edt(~core, return_distances=False, return_indices=True)
    rgb = rgba[..., :3].copy()
    rgb[~core] = rgb[tuple(nearest[:, ~core])]
    rgb = np.pad(rgb, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    matte = np.repeat(np.pad(mask, pad)[..., None], 3, axis=2)
    return np.stack((rgb, matte))


def _combine(raw, enlarged, pad):
    h, w = raw.shape[:2]
    sl = slice(pad * 4, -pad * 4)
    colour, alpha = enlarged[:, sl, sl].astype(np.float32)
    expected = cv2.resize(
        raw[..., 3].astype(np.float32), (4 * w, 4 * h), interpolation=cv2.INTER_CUBIC
    ).clip(0, 255)
    # Bound matte displacement and keep unsupported wisps out of zero alpha.
    matte = alpha.mean(2)
    stable = cv2.dilate(expected, np.ones((3, 3), np.uint8)) > 2
    matte = np.where(stable, expected + 0.77 * np.clip(matte - expected, -78, 78), 0)
    matte[expected >= 254] = 255
    # Anchor low frequency colour to the painted plate; allow detail at
    # the new resolution without repainting shadows or making skin waxy.
    low = cv2.resize(colour, (w, h), interpolation=cv2.INTER_AREA)
    residual = raw[..., :3].astype(np.float32) - low
    residual *= (raw[..., 3:4].astype(np.float32) / 255.0) ** 2
    colour += 0.85 * cv2.resize(residual, (4 * w, 4 * h), interpolation=cv2.INTER_CUBIC)
    pixels = np.dstack((colour, matte))
    pixels[matte < 0.5] = 0
    result = Image.fromarray(np.rint(pixels).clip(0, 255).astype(np.uint8))
    check = np.asarray(result.resize((w, h), Image.Resampling.LANCZOS)).astype(float)
    coverage = float(raw[..., 3].sum())
    alpha_change = float(np.abs(check[..., 3] - raw[..., 3]).sum() / max(coverage, 1))
    mean_delta = float(
        np.abs(check[..., :3] * check[..., 3:4] - raw[..., :3].astype(float) * raw[..., 3:4]).sum()
        / max(3 * coverage, 1)
    )
    return result, {"alpha_relative_l1": round(alpha_change, 5), "colour_mae": round(mean_delta, 3)}


def prepare_portrait(manifest, mode="required"):
    """Only work on a generated staging layout, never edit a submitted source."""
    manifest = Path(manifest)
    if mode == "native":
        # This choice affects only texture density. Preserve every RGBA byte and
        # all layer coordinates. Keep a durable record even after re-binding.
        report = dict(
            version=1, status="skipped", method="keep_native", reason="native_requested", layers={}
        )
        manifest.with_name("portrait-detail.json").write_text(json.dumps(report, indent=2))
        return report
    if mode != "required":
        raise ValueError("Invalid portrait mode")
    root = manifest.parent
    layout = json.loads(manifest.read_bytes())
    # A shared PNG may serve a different role at a different density. Do not
    # change the original behind an unselected layer or change its dimensions.
    paths = Counter((root / r["image"]["path"]).resolve() for r in layout["layers"])
    assets = [
        r
        for r in layout["layers"]
        if _eligible(r) and paths[(root / r["image"]["path"]).resolve()] == 1
    ]
    if not assets:
        return {}
    engine = _worker()
    model = weights_path()
    if not engine.is_file() or not model.is_file():
        raise ValueError("Install PyTorch and the pinned Real-ESRGAN weights. See README.md")
    report = {
        "version": 1,
        "method": "realesr-animevideov3",
        "model_sha256": SHA256,
        "status": "complete",
        "layers": {},
    }
    pad = 10
    with tempfile.TemporaryDirectory(prefix="local-portrait-") as dest:
        folder = Path(dest)
        jobs = []
        total = 0
        for i, row in enumerate(assets):
            image = (root / row["image"]["path"]).resolve()
            if not image.is_relative_to(root.resolve()):
                raise ValueError("人像素材不在工程中")
            with Image.open(image) as im:
                if im.size != (row["image"]["width"], row["image"]["height"]):
                    raise ValueError("纹理尺寸与清单不一致")
                raw = np.asarray(im.convert("RGBA"))
            if not raw[..., 3].any() or total + raw.shape[0] * raw.shape[1] > 900_000:
                continue
            total += raw.shape[0] * raw.shape[1]
            temp = folder / f"tile-{i}.npy"
            np.save(temp, _tile(raw, pad))
            jobs.append((temp, raw, image, row))
        if not jobs:
            return {"status": "not_applicable", "method": "keep_native"}
        try:
            subprocess.run(
                [
                    str(engine),
                    "-I",
                    str(Path(__file__).with_name("_sr_worker.py")),
                    str(folder),
                    str(model),
                ],
                check=True,
                timeout=200,
            )
        except (OSError, subprocess.SubprocessError) as error:
            # All inputs are still pristine if the isolated process fails.
            raise ValueError(
                "Portrait inference failed. Check model integrity and PyTorch."
            ) from error
        for temp, raw, image, row in jobs:
            enlarged = np.load(temp.with_suffix(".out.npy"), allow_pickle=False)
            result, metrics = _combine(raw, enlarged, pad)
            info = report["layers"][row.get("id") or row["name"]] = {
                "before": [raw.shape[1], raw.shape[0]],
                **metrics,
                "original_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
            }
            if metrics["alpha_relative_l1"] > 0.13 or metrics["colour_mae"] > 16:
                info["status"] = "kept_native"
                continue
            result.save(image)
            row["image"].update(width=result.width, height=result.height)
            info.update(
                status="enhanced",
                after=list(result.size),
                sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
            )
    manifest.write_text(json.dumps(layout, ensure_ascii=False, indent=2))
    (root / "portrait-detail.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report
