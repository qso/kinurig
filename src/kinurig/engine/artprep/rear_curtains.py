"""Recover full-length lateral locks from a single large, painted back-hair plate."""

import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from ..qa.split_fidelity import compare_paint

REAR_HAIR = [
    "empty white layer",
    (
        "CENTRAL back hair only: the nape backing and central long waves. Remove both outer broad "
        "side curtains, paint the hidden center cleanly behind them. Preserve the exact source "
        "silhouette where it is not overlapped by a separated side curtain. No duplicating the "
        "outside curls or their contour, no extra bangs or scalp"
    ),
    (
        "a single continuous broad outer back hair curtain on the VIEWER'S LEFT only: follow its "
        "actual painted S-curves from a tapered hidden side root at temple height through the "
        "middle all the way to its lower curling tips. Include its own highlights and flyaway edges. "
        "No central nape or scalp, no strands from the right"
    ),
    (
        "a single continuous broad outer back hair curtain on the VIEWER'S RIGHT only, from a "
        "tapered hidden root at temple height to the full length of its lower curves and flyaways. "
        "Keep all strands at the exact original position. No central nape or repeated scalp"
    ),
]


async def prepare_rear_curtains(provider, hair, work):
    dest = work / "rear_curtains"
    if dest.is_dir():
        return dest
    with Image.open(hair / "layer1.png") as source:
        plate = source.convert("RGBA")
    bounds = plate.getchannel("A").point(lambda value: 255 if value > 72 else 0).getbbox()
    if not bounds:
        return None
    l, t, r, b = bounds
    if b - t < 0.33 * plate.height or r - l < 0.27 * plate.width:
        return None
    from .pass_cache import locked_artwork

    async with locked_artwork(dest):
        if dest.is_dir():
            return dest
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            out = Path(tmp) / "pass"
            out.mkdir()
            white = Image.new("RGB", plate.size, "white")
            white.paste(plate, mask=plate.getchannel("A"))
            white.save(out / "input.png")
            arts = await provider.decompose_layers(out / "input.png", REAR_HAIR, out, "layer")
            (out / "usage.json").write_text(
                json.dumps([a.cost.model_dump() for a in arts if a.cost])
            )
            out.rename(dest)
    return dest


def register_rear_curtains(source, folder):
    """One owner supplies each exposed brushstroke; inpainted central hair remains under the locks."""
    from .anatomy import read_pass
    from .drapery import separate_shared_hem

    shape = source.shape[:2][::-1]
    pieces = [read_pass(folder, i, shape, semantic_tag="hair_fibres") for i in (1, 2, 3)]
    for curtain in pieces[1:]:
        separate_shared_hem(pieces[0], curtain)
    alphas = np.stack([part[..., 3] for part in pieces])
    visible = source[..., 3] > 38
    union = alphas.max(axis=0) > 38
    overlap = np.count_nonzero(visible & union) / max(1, np.count_nonzero(visible | union))
    if overlap < 0.78:
        raise ValueError(f"后发精拆与原后发轮廓配准不足（IoU {overlap:.3f}）")
    centers = [np.median(np.nonzero(p[..., 3] > 80)[1]) for p in pieces[1:]]
    if not all(np.isfinite(centers)) or abs(centers[1] - centers[0]) < 0.12 * shape[0]:
        raise ValueError("左右后发发帘重合，请复核后发精拆")
    if centers[0] > centers[1]:
        pieces[1], pieces[2] = pieces[2], pieces[1]
        alphas[[1, 2]] = alphas[[2, 1]]
    # Preserve the generated mattes inside the parent. A per-pixel choice of the
    # closest RGB cuts holes through real gradients where both overlapping locks
    # are similar. Adjust only the combined coverage and the visible colour.
    box = Image.fromarray(source).getbbox()
    l, t, r, b = box
    roi = np.s_[t:b, l:r]
    ref = source[roi]
    raw = alphas[:, t:b, l:r].astype(np.float32) / 255
    alpha = ref[..., 3].astype(np.float32) / 255
    no_ink = raw.max(axis=0) <= 0
    if np.any(no_ink & (alpha > 0)):
        nearest = distance_transform_edt(no_ink, return_distances=False, return_indices=True)
        donor = raw.argmax(axis=0)[tuple(nearest)]
        for i in range(len(pieces)):
            raw[i, no_ink & (donor == i)] = 1
    density = -np.log1p(-np.minimum(raw, 1 - 1e-7))
    target = -np.log1p(-np.minimum(alpha, 1 - 1e-7))
    corrected = -np.expm1(-density * target / np.maximum(density.sum(axis=0), 1e-8))
    raw_coverage = 1 - np.prod(1 - raw, axis=0)
    already_right = np.rint(255 * raw_coverage).astype(np.uint8) == ref[..., 3]
    corrected[:, already_right] = raw[:, already_right]
    a8 = np.rint(255 * corrected).astype(np.uint8)
    scale = np.ones_like(alpha)
    weights = np.empty_like(raw)
    for i in reversed(range(len(pieces))):
        weights[i] = (a8[i] / 255) * scale
        scale -= weights[i]
    weights /= np.maximum(weights.sum(axis=0), 1e-8)
    rgb = np.stack([piece[roi][..., :3] for piece in pieces]).astype(np.float32)
    wanted = ref[..., :3].astype(np.float32)
    mixed = (rgb * weights[..., None]).sum(axis=0)
    delta = wanted - mixed
    # Preserve relative hue and shading from independently painted materials. Only
    # visible source-over contributions participate; hidden hair keeps its own art.
    room = np.where(delta >= 0, 255 - rgb, rgb)
    proportion = delta / np.maximum((room * weights[..., None]).sum(axis=0), 1e-7)
    rgb += np.where(weights[..., None] > 1e-7, room * proportion, 0)
    for i, piece in enumerate(pieces):
        piece[:] = 0
        piece[roi][..., :3] = np.rint(np.clip(rgb[i], 0, 255)).astype(np.uint8)
        piece[roi][..., 3] = a8[i]
        piece[piece[..., 3] == 0] = 0
    restack = Image.fromarray(pieces[0])
    for piece in pieces[1:]:
        restack.alpha_composite(Image.fromarray(piece))
    report = compare_paint(Image.fromarray(source), restack)
    report["silhouette_iou_before_registration"] = round(overlap, 4)
    if max(report["max_rgb_error"], report["max_alpha_error"]) > 2:
        raise ValueError("完整后发发帘在黑白背景上的重组失败")
    return pieces, report
