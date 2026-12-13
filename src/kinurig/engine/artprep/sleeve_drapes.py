"""Separate free-hanging chiffon from an arm plate before the limb is rigged or replaced."""

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ARM_SILK = [
    "blank white",
    (
        "the complete ARM ON THE VIEWER'S LEFT only, including its fitted jewellery, rigid upper-arm "
        "clasp, arm skin through the elbow and wrist, bracelet, palm and every original fingertip. "
        "Remove ALL loose hanging streamers or gauze. Complete matching bare skin behind sheer "
        "fabric. The arm ends at the fingertips; no other body, free fabric or floating paint"
    ),
    (
        "the complete ARM ON THE VIEWER'S RIGHT only, including its fitted jewellery, rigid upper-arm "
        "clasp, clean skin under the gauze from shoulder through elbow, wrist, hand and fingertips. "
        "Remove ALL loose hanging chiffon, scarves and ribbons; no dangling fabric of any kind"
    ),
    (
        "the complete separate hanging SLEEVE SILK ON THE VIEWER'S LEFT, from its hidden attachment "
        "under the upper-arm clasp down to its very last curl. Preserve every fold, embroidery and "
        "soft edge, fill its shape where the forearm or hand hides it. No clasp, skin, glove, hand or skirt"
    ),
    (
        "the complete separate hanging SLEEVE SILK ON THE VIEWER'S RIGHT, from the hidden upper-arm "
        "attachment to its tip, including the underpaint behind the hand. No skin, clasp, hand or skirt"
    ),
]


def _paint_box(path):
    with Image.open(path) as image:
        return image.getchannel("A").point(lambda a: 255 if a > 48 else 0).getbbox()


def needs_sleeve_pass(limbs):
    bounds = [_paint_box(limbs / f"layer{i}.png") for i in range(1, 5)]
    if not all(bounds):
        return False
    with Image.open(limbs / "layer3.png") as image:
        width = image.width
    hip = np.median([rect[1] for rect in bounds[:2]])
    leg = np.median([rect[3] - rect[1] for rect in bounds[:2]])
    # A normal relaxed hand ends around the upper thigh. Material reaching well
    # below it on a broad arm plate needs a separate drawable and shoulder mount.
    return any(
        bottom > hip + 0.38 * leg and right - left > 0.11 * width
        for left, _, right, bottom in bounds[2:]
    )


async def prepare_sleeve_pass(provider, limbs, work):
    dest = work / "sleeve_drapes"
    if dest.is_dir():
        return dest
    if not needs_sleeve_pass(limbs):
        return None
    from .pass_cache import locked_artwork

    async with locked_artwork(dest):
        if dest.is_dir():
            return dest
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            out = Path(tmp) / "pass"
            out.mkdir()
            with (
                Image.open(limbs / "layer3.png") as left,
                Image.open(limbs / "layer4.png") as right,
            ):
                arms = Image.alpha_composite(left.convert("RGBA"), right.convert("RGBA"))
            white = Image.new("RGB", arms.size, "white")
            white.paste(arms, mask=arms.getchannel("A"))
            white.save(out / "input.png")
            artifacts = await provider.decompose_layers(
                out / "input.png", ARM_SILK, out, "layer", optional_indices={3, 4}
            )
            (out / "usage.json").write_text(
                json.dumps([art.cost.model_dump() for art in artifacts if art.cost])
            )
            out.rename(dest)
    return dest


def remove_repeated_silk(under, silk):
    """Remove only registered copies: retain any different skirt fabric painted beneath them."""
    box = Image.fromarray(silk).getbbox()
    if not box:
        return 0
    l, t, r, b = box
    margin = max(8, round((r - l) * 0.035))
    ys = slice(max(0, t - margin), min(under.shape[0], b + margin))
    xs = slice(max(0, l - margin), min(under.shape[1], r + margin))
    base, outer = under[ys, xs], silk[ys, xs]
    ba, sa = base[..., 3], outer[..., 3]
    common = (ba > 70) & (sa > 70)
    if common.sum() < 35:
        return 0
    difference = np.abs(base[..., :3].astype(np.int16) - outer[..., :3]).max(axis=2)
    close = common & (difference < 32)
    window = max(5, round((r - l) * 0.024) | 1)
    smooth = lambda a: cv2.boxFilter(a.astype(np.float32), -1, (window, window), normalize=False)

    # The loose silk and fitted skirt may have the same lilac dye. Require matching
    # painted edges or matching outside contours as well as similar local pigment.
    def edges(part):
        composited = (100 + (part[..., :3].astype(float) - 100) * (part[..., 3:] / 255)).astype(
            np.uint8
        )
        return cv2.Canny(cv2.cvtColor(composited, cv2.COLOR_RGB2GRAY), 26, 63)

    edge = edges(outer) > 0
    base_edge = cv2.dilate(edges(base), np.ones((5, 5), np.uint8)) > 0
    radius = max(11, window * 3) | 1
    coarse = lambda a: cv2.boxFilter(a.astype(np.float32), -1, (radius, radius), normalize=False)
    edge_count = coarse(edge & (sa > 30))
    matched_edge = coarse(edge & base_edge & (sa > 30)) >= 0.62 * np.maximum(2, edge_count)
    same = common & (smooth(close) >= 0.62 * np.maximum(1, smooth(common))) & matched_edge
    if same.sum() < max(35, 0.13 * common.sum()):
        return 0
    # Neighbourhood can complete antialiasing around a confirmed matching patch,
    # but stops at a distinct border originally belonging to the skirt.
    grown = cv2.dilate(same.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    soft_owner = cv2.dilate((sa > 18).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    cut = grown & soft_owner & (ba > 0)
    if not cut.any():
        return 0
    old_alpha = ba.copy()
    donors = (old_alpha > 110) & ~cut
    if not donors.any():
        base[cut] = 0
        return int(cut.sum())
    # Keep only a small underlap at a free silhouette. If material continues on both
    # sides of a narrow stripe, reconstruct the underlying garment across that stripe.
    distance = cv2.distanceTransform((~donors).astype(np.uint8), cv2.DIST_L2, 5)
    stitched = cut & (distance <= max(4, window * 0.45))
    for y in np.flatnonzero(cut.any(axis=1)):
        cols = np.flatnonzero(cut[y])
        for run in np.split(cols, np.flatnonzero(np.diff(cols) != 1) + 1):
            a, z = run[0], run[-1] + 1
            if not a or z == base.shape[1] or len(run) > base.shape[1] * 0.32:
                continue
            if donors[y, a - 1] and donors[y, z]:
                left = base[y, a - 1, :3].astype(int)
                if np.abs(left - base[y, z, :3]).max() < 63:
                    stitched[y, run] = True
    # Extend donor colour before inpainting to avoid sampling invisible black RGBA.
    from scipy.ndimage import distance_transform_edt

    indices = distance_transform_edt(~donors, return_distances=False, return_indices=True)
    colors = np.where(donors[..., None], base[..., :3], base[tuple(indices)][..., :3])
    paint = cv2.inpaint(colors, cut.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    base[cut] = 0
    base[stitched, :3] = paint[stitched]
    ba[stitched] = old_alpha[stitched]
    return int(cut.sum())
