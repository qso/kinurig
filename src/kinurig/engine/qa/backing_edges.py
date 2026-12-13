"""Flag narrow, flat extensions ending on a material crop line for visual review."""

import json

import numpy as np
from PIL import Image


def _tabs(mask):
    """Look for a ledge with two sharp steps. Preserve one-sided ramps and points."""
    h, w = mask.shape
    if min(h, w) < 32:
        return
    depth = np.argmax(mask, axis=0)
    depth[~mask.any(axis=0)] = h
    runs = np.flatnonzero(np.diff(np.pad(depth <= 1, 1))).reshape(-1, 2)
    for a, b in runs:
        width = b - a
        if not 4 <= width <= w * 0.06:
            continue
        step = max(2, int(np.ceil(width * 0.3)))
        if a < step or b + step > w:
            continue
        shoulders = depth[[a - step, b + step - 1]]
        height = int(min(shoulders))
        if height < max(4, 0.55 * width) or max(shoulders) > 3 * width:
            continue
        if mask[1:height, a:b].mean() < 0.9:
            continue
        yield int(a), int(b), height


def inspect_edges(manifest, proof):
    """Use the registered target masks at source resolution, independent of the pose."""
    layers = {r.get("id"): r for r in json.loads(manifest.read_bytes())["layers"]}
    targets = sorted({r["target"] for r in proof["rules"]})
    flags = []
    for name in targets:
        row = layers[name]
        with Image.open(manifest.parent / row["image"]["path"]) as image:
            mask = np.asarray(image.convert("RGBA"))[:, :, 3] >= 128
        h, w = mask.shape
        for side, face, rect in (
            ("top", mask, lambda a, b, d: [a, 0, b, d]),
            ("bottom", mask[::-1], lambda a, b, d, h=h: [a, h - d, b, h]),
            ("left", mask.T, lambda a, b, d: [0, a, d, b]),
            ("right", mask[:, ::-1].T, lambda a, b, d, w=w: [w - d, a, w, b]),
        ):
            for a, b, d in _tabs(face):
                flags.append({"layer": name, "side": side, "source_box": rect(a, b, d)})
    return {"targets": len(targets), "flags": flags}
