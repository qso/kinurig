"""Recover missing closed lash pigment from the existing local expression, including flat artwork."""

import json

import numpy as np
from PIL import Image

from ..models.schemas import LayoutManifest
from ..packaging.layout_manifest import write_layout_manifest
from .eye_paint import _aperture, _closed_lid, _over, _plate, _sample, _write


def _coverage(delta, unit, amplitude, denominator):
    amount = delta @ unit
    similar = np.linalg.norm(delta - amount[..., None] * unit, axis=2) < amplitude * 0.58
    marks = (amount > amplitude * 0.42) & similar & denominator
    return float(marks.any(axis=0).sum()) / max(1, int(denominator.any(axis=0).sum()))


def restore_missing_blinks(manifest, head_box, bare_file, hair_file, expression_file):
    root = manifest.parent
    layout = LayoutManifest.model_validate_json(manifest.read_bytes())
    whites = [r for r in layout.layers if {"eye", "white"} <= set(r.tags) and not r.variant]
    x, y, width = head_box
    rect = (x, y, width, width)
    proof = {}
    with (
        Image.open(bare_file) as base,
        Image.open(hair_file) as locks,
        Image.open(expression_file) as closed,
    ):
        for white in whites:
            lid = next(
                (
                    r
                    for r in layout.layers
                    if r.group == white.group and {"eye", "closed"} <= set(r.tags)
                ),
                None,
            )
            if not lid:
                continue
            r = white.rect
            mid, span = r.left + r.width * 0.5, r.width
            box = (
                int(np.floor(mid - span * 0.90)),
                int(np.floor(r.top - span * 0.42)),
                int(np.ceil(mid + span * 0.90)),
                int(np.ceil(r.top + r.height + span * 0.34)),
            )
            scale = min(5, max(2, int(np.ceil(white.image.width / span))))
            native_width = span * scale
            limits = _aperture(_plate(root, white, box, scale), native_width)
            if not limits:
                continue
            top, bottom, l, r = limits
            expression = np.asarray(_sample(closed, rect, box, scale))
            raw_skin = np.asarray(_sample(base, rect, box, scale))
            skin = raw_skin[..., :3].astype(np.float32)
            hair = np.asarray(_sample(locks, rect, box, scale))[..., 3] / 255
            valid = raw_skin[..., 3] > 150
            yy, xx = np.indices(valid.shape)
            u = (xx - (l + r) / 2) / native_width
            visible = (abs(u) < 0.48) & (hair < 0.35) & valid
            candidate = _closed_lid(
                expression, skin, skin, top, bottom, native_width, u, hair, valid
            )
            if candidate is None:
                continue
            new = _over(skin, candidate) - skin
            intensity = np.linalg.norm(new, axis=2)
            denominator = (
                visible & (yy > (top - 0.06 * native_width)) & (yy < (bottom + 0.09 * native_width))
            )
            candidates = intensity[denominator]
            if not len(candidates):
                continue
            pigment = denominator & (intensity >= max(35, np.percentile(candidates, 80)))
            if pigment.sum() < native_width * 0.50:
                continue
            vector = np.median(new[pigment], axis=0)
            amplitude = float(np.linalg.norm(vector))
            if amplitude < 35:
                continue
            unit = vector / amplitude
            old = _over(skin, _plate(root, lid, box, scale)) - skin

            before = _coverage(old, unit, amplitude, denominator)
            after = _coverage(new, unit, amplitude, denominator)
            # A sound blink may have a deliberately different arc from a smiling expression.
            # Its existing drawing is retained if pigment already spans the eye.
            if before >= 0.65 or after < 0.65 or after - before < 0.24:
                continue
            if _write(root, lid, candidate, box, scale):
                proof[white.id] = {
                    "source": "registered_expression",
                    "previous_pigment_coverage": round(before, 4),
                    "recovered_pigment_coverage": round(after, 4),
                }
    if proof:
        write_layout_manifest(layout, manifest)
        (root / "eye-paint.json").write_text(json.dumps(proof, indent=2))
    return proof
