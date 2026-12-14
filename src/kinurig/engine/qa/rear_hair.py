"""Inspect the independent backing in the face footprint, before and after rigging."""

from __future__ import annotations

import json

import cv2
import numpy as np
from PIL import Image


def face_core(alpha):
    """Keep an inset reference area, avoiding outlines and antialiasing."""
    _, x = np.nonzero(alpha >= 160)
    if not len(x) or np.ptp(x) < 16:
        return None
    padded = np.pad(np.uint8(alpha >= 160), 1)
    inset = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    core = inset > max(2, float(np.ptp(x)) * 0.075)
    return core if core.any() else None


def _project(layer, root, region):
    """Read alpha in layout coordinates, respecting the per-part image density."""
    r = layer["rect"]
    p = (root / layer["image"]["path"]).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ValueError("分件贴图路径超出素材目录")
    with Image.open(p) as im:
        alpha = im.convert("RGBA").getchannel("A")
    sx, sy = alpha.width / r["width"], alpha.height / r["height"]
    size = tuple(round(region[k]) for k in ("width", "height"))
    transform = (
        sx * region["width"] / size[0],
        0,
        sx * (region["left"] - r["left"]),
        0,
        sy * region["height"] / size[1],
        sy * (region["top"] - r["top"]),
    )
    placed = alpha.transform(size, Image.Transform.AFFINE, transform, Image.Resampling.BILINEAR)
    return np.asarray(placed).astype(np.float32) * (layer.get("opacity", 1) / 255)


def inspect_rear(layers, root):
    """Absence of a long-hair plate is not by itself a defect (e.g. cropped hair)."""
    active = [
        r
        for r in layers
        if r.get("visible", True)
        and not r.get("reference")
        and not r.get("variant")
        and r.get("opacity", 1) > 0
    ]
    faces = [i for i, r in enumerate(active) if r.get("tags") == ["face"]]
    if len(faces) != 1:
        return {"status": "not_applicable", "reason": "没有单一脸底"}
    region = active[faces[0]]["rect"]
    rear = [r for r in active[: faces[0]] if {"hair", "back"} <= set(r.get("tags", []))]
    if not rear or min(region["width"], region["height"]) < 16:
        return {"status": "not_applicable", "reason": "没有脸下独立后发或脸底过小"}
    core = face_core(_project(active[faces[0]], root, region) * 255)
    if core is None:
        return {"status": "not_applicable", "reason": "脸底有效范围过小"}
    transmittance = np.ones(core.shape, np.float32)
    for layer in rear:
        transmittance *= 1 - _project(layer, root, region)
    unsupported = core & (transmittance > 1 - 160 / 255)
    return {
        "status": "measured",
        "layers": len(rear),
        "core_px": int(core.sum()),
        "unsupported_px": int(unsupported.sum()),
        "rear_support_pct": round(float(100 - 100 * unsupported.sum() / core.sum()), 2),
    }


def contact_history(root):
    """Summarize registration evidence, not a count of visible defects."""
    merged = {}
    for name in ("source-paint.json", "motion-surfaces.json"):
        file = root / name
        if not file.is_file():
            continue
        records = json.loads(file.read_bytes())
        if name == "motion-surfaces.json":
            records = records.get("layers", {})
        for key, row in records.items():
            if not isinstance(row, dict):
                continue
            for kind in ("moving_contact", "internal_join_pixels", "strand_edge", "neck_join"):
                if kind in row:
                    merged.setdefault(key, {})[kind] = row[kind]
    contacts = [r["moving_contact"] for r in merged.values() if "moving_contact" in r]
    return {
        "layers": merged,
        "moving_hair_layers": len(contacts),
        **{
            k: sum(int(c.get(k, 0)) for c in contacts)
            for k in ("edge_pairs", "jumps_before", "jumps_after")
        },
    }
