"""Recover omitted coloured hair ribbons from the approved art before rigging."""

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .pass_cache import locked_artwork

PLATES = [
    (
        "all remaining artwork with the separate long flyaway accent tresses removed, including "
        "the ordinary backing hair"
    ),
    (
        "ONLY the airy broad S-curled brighter ombre flyaway hair tress on the VIEWER'S LEFT, "
        "separated from the ordinary rear hair by a wide loop of negative space. It grows from the "
        "hair above the ear/temple and sweeps to the OUTSIDE of the bare shoulder before drifting "
        "back behind the forearm. Preserve the reference's exact graduated dye colours and each "
        "original fine hair filament and original curling silhouette. Complete the underlying "
        "tress where a necklace, chain or garment crosses it. Exclude the usual face-framing curl "
        "against the chest. No pendant, ribbon tied to the upper arm, skin, bodice, clasp or "
        "ordinary backing hair. Preserve the exact shape and registration, original soft "
        "transparency, blank if absent"
    ),
    (
        "ONLY a matching bright ombre accent flyaway hair tress on the VIEWER'S RIGHT if present "
        "as a distinct strand in the drawing, outside the face-framing curls. FULLY TRANSPARENT if "
        "there is no actual distinct right accent tress. No ordinary backing hair, jewellery, "
        "shoulder-mounted silk, body or outfit. Retain its genuine source shape, colour and "
        "registration"
    ),
]


def omission_mask(work):
    def read(path):
        with Image.open(path) as image:
            size = (550, round(image.height * 550 / image.width))
            return np.array(image.convert("RGBA").resize(size, Image.Resampling.LANCZOS))

    ref = read(work / "canvas.png")
    rear, body, face, front = (read(work / "macro" / f"layer{i}.png") for i in (1, 2, 3, 5))
    face_box = Image.fromarray(np.uint8(face[..., 3] >= 128) * 255).getbbox()
    if not face_box:
        return None
    x, y, r, b = face_box
    yy, xx = np.indices(ref.shape[:2])
    root_y = y + 0.30 * (b - y)
    lateral = (yy > root_y) & ((xx < x + 0.20 * (r - x)) | (xx > r - 0.20 * (r - x)))
    near_rear = cv2.distanceTransform((rear[..., 3] < 55).astype(np.uint8), cv2.DIST_L2, 5)
    eligible = lateral & (near_rear < 0.33 * (r - x)) & (body[..., 3] < 30) & (front[..., 3] < 50)
    # A distinct strand either extends the silhouette, or differs substantially in
    # hue/lightness from the independent ordinary backing hair. Disregard minor AA.
    dc = np.abs(ref[..., :3].astype(np.int16) - rear[..., :3]).max(axis=2)
    initial = eligible & (ref[..., 3] > 105) & ((rear[..., 3] < 45) | (dc > 65))
    clusters = cv2.dilate(initial.astype(np.uint8), np.ones((4, 4), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(clusters)
    valid = [
        i
        for i in range(1, count)
        if stats[i, 3] > max(35, (b - y) * 0.77)
        and np.count_nonzero(initial & (labels == i)) > 0.0005 * initial.size
    ]
    return initial & np.isin(labels, valid) if valid else None


async def prepare_accent_hair(provider, work):
    root = work / "art_refinements" / "accent_hair"
    root.mkdir(exist_ok=True, parents=True)
    dest = root / "plated"
    async with locked_artwork(dest):
        if dest.exists():
            return dest
        if omission_mask(work) is None:
            return None
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            folder = Path(tmp) / "pass"
            folder.mkdir()
            result = await provider.decompose_layers(
                work / "macro_input.png", PLATES, folder, "layer", optional_indices={1, 2}
            )
            (folder / "usage.json").write_text(
                json.dumps([p.cost.model_dump() for p in result if p.cost])
            )
            folder.rename(dest)
    return dest


def registered_tresses(folder, work, size):
    """Use the actual new drawable only where the original has missing lateral hair."""
    from .anatomy import read_pass

    witness = omission_mask(work)
    if witness is None:
        return []
    support = cv2.resize(witness.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    radius = max(3, round(size[0] * 0.009))
    support = cv2.dilate(support, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)) > 0
    with Image.open(work / "canvas.png") as im:
        ref = np.array(im.convert("RGBA"))
    rear, body, front = (
        read_pass(work / "macro", i, size, semantic_tag="hair_fibres") for i in (1, 2, 5)
    )
    face_locks = read_pass(work / "hair_detail", 2, size, semantic_tag="hair_fibres")
    available = (body[..., 3] < 12) & (front[..., 3] < 12)
    pieces = []
    for index, suffix, side in ((1, "r", "right"), (2, "l", "left")):
        raw = read_pass(folder, index, size, semantic_tag="hair_fibres")
        core = raw[..., 3] > 72
        if core.sum() < 40:
            continue
        lower = core & (ref[..., 3] > 64) & available
        witnessed = lower & support
        if witnessed.sum() < max(40, 0.065 * core.sum()) or lower.sum() < 50:
            continue
        delta = np.abs(raw[..., :3].astype(np.int16) - ref[..., :3]).max(axis=2)
        existing = np.abs(rear[..., :3].astype(np.int16) - ref[..., :3]).max(axis=2)
        novel = witnessed & ((rear[..., 3] < 32) | (delta + 13 < existing))
        if novel.sum() < 0.29 * witnessed.sum() or np.median(delta[witnessed]) >= 100:
            continue
        # At a fork the model sometimes returns both the new tress and an existing
        # face-framing lock. The independently painted face lock owns that branch.
        shared = (raw[..., 3] > 48) & (face_locks[..., 3] > 48)
        shared_color = np.abs(raw[..., :3].astype(np.int16) - face_locks[..., :3]).max(axis=2)
        duplicate = shared & (shared_color < 38)
        if shared.sum() > 48 and duplicate.sum() > 0.72 * shared.sum():
            radius = max(2, round(size[0] * 0.0035))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
            cut = cv2.dilate(duplicate.astype(np.uint8), kernel) > 0
            known_edge = cv2.dilate((face_locks[..., 3] > 5).astype(np.uint8), kernel) > 0
            raw[cut & known_edge] = 0
        # Preserve clean independently painted fibres where a necklace, a shoulder
        # or another free lock crosses. Only direct exposure can transfer the original.
        empty_back = available & (rear[..., 3] < 4)
        visible = (raw[..., 3] > 6) & (ref[..., 3] > 1) & empty_back & (delta < 75)
        raw[visible] = ref[visible]
        raw[empty_back & (ref[..., 3] < 1)] = 0
        pieces.append(
            (f"accent_lock_{suffix}", raw, "hair back side " + side, "Hair/Rear/SwingHair")
        )
    return pieces
