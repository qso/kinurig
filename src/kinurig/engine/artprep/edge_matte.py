"""Reduce white matte spill where both the source silhouette and the cut agree."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree


def _evidence(rgba, radius, eligible=None):
    """Project the color of a translucent pixel onto its local ink-to-white line."""
    alpha = rgba[..., 3]
    soft = (alpha >= 28) & (alpha <= 221)
    if eligible is not None:
        soft &= eligible
    y, x = np.nonzero(soft)
    if not len(x):
        return 0, None
    solid = (alpha >= 245).astype(np.uint8)
    edge = solid - cv2.erode(solid, np.ones((3, 3), np.uint8))
    coords = np.column_stack(np.nonzero(edge))
    if not len(coords):
        return 0, None
    distance, nearest = cKDTree(coords).query(np.column_stack((y, x)), distance_upper_bound=radius)
    ok = np.isfinite(distance)
    y, x = y[ok], x[ok]
    count = len(y)
    if not count:
        return 0, None
    v, u = coords[nearest[ok]].T
    rgb = rgba[y, x, :3].astype(np.float32)
    ink = rgba[v, u, :3].astype(np.float32)
    coverage = alpha[y, x].astype(np.float32) / 255
    axis = 255 - ink
    delta = rgb - ink
    t = np.sum(axis * delta, axis=1) / np.maximum(1, np.sum(axis**2, axis=1))
    error = np.max(np.abs(delta - t[:, None] * axis), axis=1)
    # Exclude near-white highlights, a change in hue and bright opaque paint.
    # Require whitening to track the missing coverage, not just luminance.
    ratio = t / (1 - coverage)
    good = (
        (delta.max(axis=1) > 22)
        & (t > 0.17)
        & (error < 13)
        & (axis.mean(axis=1) > 44)
        & (ratio > 0.58)
        & (ratio < 1.45)
    )
    if not good.any():
        return count, None
    correction = np.minimum(delta, (t[:, None] * axis)).clip(0, 95) * 0.72
    return count, (y[good], x[good], np.rint(rgb[good] - correction[good]).clip(0, 255))


def _sealed(root):
    """Never invalidate or re-sign manual registrations and joint geometry."""
    protected = set()
    for name in ("backing-plates.json", "drapery-ownership.json"):
        path = root / name
        if path.is_file():
            protected.update(json.loads(path.read_bytes()).get("published_layout_rgba_sha256", {}))
    path = root / "motion-surfaces.json"
    if path.is_file():
        data = json.loads(path.read_bytes())
        protected.update(data.get("articulation", {}).get("receipts", {}))
        for strip in data.get("strips", {}).values():
            protected.update(piece["layer"] for piece in strip["segments"])
    return protected


def clean_silhouette(manifest):
    """Run once on a generated staging layout. Do not erode alpha or edit the reference."""
    manifest = Path(manifest).resolve()
    root = manifest.parent
    layout = json.loads(manifest.read_bytes())
    layers = layout["layers"]
    marker = root / "edge-matte.json"
    if marker.is_file():
        return json.loads(marker.read_bytes())
    refs = [r for r in layers if r.get("reference")]
    if len(refs) != 1:
        return {}
    paths = [(root / r["image"]["path"]).resolve() for r in layers]
    if any(not p.is_relative_to(root) for p in paths):
        raise ValueError("分层图像必须位于当前工程内")
    used = Counter(paths)
    ref = refs[0]
    rect = ref["rect"]
    with Image.open(root / ref["image"]["path"]) as im:
        if im.width * im.height > 16_000_000:
            return {}
        original = np.asarray(im.convert("RGBA"))
    sx, sy = im.width / rect["width"], im.height / rect["height"]
    count, spots = _evidence(original, 2.5 * min(3, max(sx, sy)))
    evidence = len(spots[0]) if spots else 0
    sealed = _sealed(root)
    report = {
        "version": 1,
        "examined": count,
        "suspect": evidence,
        "layers": {},
        "protected": sorted(sealed),
        "hashes": {},
    }
    if evidence >= max(36, 0.055 * count):
        support = np.zeros(original.shape[:2], np.uint8)
        support[spots[:2]] = 1
        support = cv2.dilate(support, np.ones((3, 3), np.uint8))
        for i, (row, path) in enumerate(zip(layers, paths, strict=True)):
            if row.get("id") in sealed:
                continue
            if row.get("reference") or row.get("variant") or used[path] != 1:
                continue
            if not row.get("visible", True) or set(row.get("tags", ())) & {
                "eye",
                "mouth",
                "nose",
                "brow",
                "face",
                "shadow",
                "glow",
            }:
                continue
            box = row["rect"]
            with Image.open(path) as im:
                if im.width * im.height > 16_000_000:
                    continue
                rgba = np.array(im.convert("RGBA"))
            dx = box["width"] * sx / im.width
            dy = box["height"] * sy / im.height
            xs = np.floor(
                (box["left"] - rect["left"]) * sx + (np.arange(im.width) + 0.5) * dx
            ).astype(int)
            ys = np.floor(
                (box["top"] - rect["top"]) * sy + (np.arange(im.height) + 0.5) * dy
            ).astype(int)
            keep = (xs >= 0) & (xs < support.shape[1])
            valid = (ys >= 0) & (ys < support.shape[0])
            eligible = support[
                np.ix_(ys.clip(0, support.shape[0] - 1), xs.clip(0, support.shape[1] - 1))
            ].astype(bool)
            eligible &= valid[:, None] & keep
            _, match = _evidence(rgba, min(8, max(2.5, 2.5 / min(dx, dy))), eligible)
            if match is None:
                continue
            y, x, rgb = match
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            rgba[y, x, :3] = rgb
            Image.fromarray(rgba).save(path)
            key = row.get("id") or str(i)
            report["layers"][key] = len(y)
            report["hashes"][key] = {
                "before": before,
                "after": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
    report["corrected"] = sum(report["layers"].values())
    marker.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report
