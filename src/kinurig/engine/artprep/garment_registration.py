"""Register nested silk and body materials to the isolated, approved body painting."""

import cv2
import numpy as np
from PIL import Image


def _matte_distance(a, b):
    """Maximum composited RGB difference on two opposite backgrounds."""
    aa, ba = a[..., 3:].astype(np.float32) / 255, b[..., 3:].astype(np.float32) / 255
    premult = a[..., :3] * aa - b[..., :3] * ba
    return np.maximum(np.abs(premult), np.abs(premult + 255 * (ba - aa))).max(axis=2)


def register_clothing(plates, isolated, approved):
    """Solve source-over only on corresponding visible materials; keep covered underpaint.

    Coloured chiffon cannot inherit the final RGB of an overlap as straight RGBA.
    The two references also distinguish a true dress stroke from hair in front of it.
    A stripe bounds memory independently of the character's canvas size or part count.
    """
    bounds = [Image.fromarray(p).getbbox() for _, p, _, _ in plates]
    h, w = isolated.shape[:2]
    for top in range(0, h, 96):
        bottom = min(h, top + 96)
        relevant = [i for i, b in enumerate(bounds) if b and b[1] < bottom and b[3] > top]
        if not relevant:
            continue
        left = min(bounds[i][0] for i in relevant)
        right = max(bounds[i][2] for i in relevant)
        crop = np.s_[top:bottom, left:right]
        raw = np.stack([plates[i][1][crop] for i in relevant])
        original, parent = approved[crop], isolated[crop]
        # Compare what was actually visible, including the transparency of each.
        # Where the head, a long curl or another character part crosses the dress,
        # the independently isolated parent is the only valid colour reference.
        same_surface = _matte_distance(original, parent) < 36
        target = np.where(same_surface[..., None], original, parent)
        alpha = raw[..., 3].astype(np.float32) / 255
        coverage = 1 - np.prod(1 - alpha, axis=0)
        eligible = (coverage > 0.015) & (target[..., 3] > 3)
        if not eligible.any():
            continue
        # Scale optical density only where the component mattes double-count or
        # under-count the parent's opacity. Opaque overlaps keep their original mattes.
        density = -np.log1p(-np.minimum(alpha, 1 - 1e-7))
        goal = -np.log1p(-np.minimum(target[..., 3] / np.float32(255), 1 - 1e-7))
        scaled = -np.expm1(-density * goal / np.maximum(density.sum(axis=0), 1e-8))
        edited = eligible & (np.abs(255 * coverage - target[..., 3]) > 1)
        alpha8 = np.where(edited, np.rint(255 * scaled), raw[..., 3]).astype(np.uint8)
        visible = np.empty_like(alpha)
        remaining = np.ones(coverage.shape, dtype=np.float32)
        for k in reversed(range(len(relevant))):
            visible[k] = remaining * (alpha8[k] / np.float32(255))
            remaining -= visible[k]
        visible /= np.maximum(1 - remaining, 1e-8)
        rgb = raw[..., :3].astype(np.float32)
        residual = target[..., :3].astype(np.float32) - (rgb * visible[..., None]).sum(axis=0)
        # Underpaint needs the artist's clean colours when the foreground moves away.
        # Attribute a high-frequency stroke to one dominant exposed contributor and
        # leave the other materials intact. Skip ambiguous, different-colour overlaps.
        owner = np.argmax(visible, axis=0)
        weight = visible.max(axis=0)
        credible = eligible & (np.abs(residual).max(axis=2) < 86)
        guard = np.zeros_like(eligible)
        for k in reversed(range(len(relevant))):
            i = relevant[k]
            material = plates[i][1][crop]
            # Opacity fractions quantify this material's local contribution, allowing
            # the straight-alpha pigment to be recovered without painting its backing.
            take = credible & (owner == k) & (weight > 0.55) & ~guard
            pigment = rgb[k] + residual / np.maximum(visible[k, ..., None], 0.05)
            within_gamut = ((pigment >= -5) & (pigment <= 260)).all(axis=2)
            take &= within_gamut
            material[take, :3] = np.rint(np.clip(pigment[take], 0, 255)).astype(np.uint8)
            material[..., 3] = alpha8[k]
            material[material[..., 3] == 0] = 0
            if "PinnedAccessory" in plates[i][3] or plates[i][0].startswith("tassel_"):
                # Respect subpixel holes and edges in a chain or pendant; they must
                # never acquire a second painted copy on the cloth immediately below.
                yy, zz = max(0, top - 3), min(h, bottom + 3)
                xx, rr = max(0, left - 3), min(w, right + 3)
                halo = cv2.dilate(plates[i][1][yy:zz, xx:rr, 3], np.ones((5, 5), np.uint8))
                guard |= halo[top - yy : bottom - yy, left - xx : right - xx] > 5
