"""Recover registered skin omitted when a clothed body is refined into smaller plates."""

import asyncio
import fcntl
import hashlib
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes

from .anatomy import read_pass, separate_ear_drops, split_jaw

GENERIC_PROMPT = (
    "Make a registered Live2D underpainting plate from this exact crop. Preserve this "
    "character's skin color, material, anatomy, brushwork and shoulder silhouette. Return only "
    "the existing throat, collarbones, upper chest and short shoulder sockets. Remove all "
    "jewelry, chains, clothing, hair, arms and face. Paint continuous skin under each former "
    "occluder. Round the top of the throat underneath the chin. Extend the skin just below "
    "the neckline. Do not extend onto the bust or below the shoulders. Keep the original "
    "scale and placement; all other pixels must be fully transparent."
)


def _box(face):
    mask = Image.fromarray(face[..., 3]).point(lambda a: 255 if a > 130 else 0)
    if not (bounds := mask.getbbox()):
        return None
    x, _, r, chin = bounds
    span, cx = r - x, (x + r) / 2
    h, w = face.shape[:2]
    return (
        (
            max(0, round(cx - 1.20 * span)),
            max(0, round(chin - 0.58 * span)),
            min(w, round(cx + 1.20 * span)),
            min(h, round(chin + 1.36 * span)),
        ),
        span,
        chin,
    )


def _missing_skin(body, face, clothes, limbs, sleeves):
    shape = _box(face)
    if not shape:
        return None
    (x, y, r, b), span, chin = shape
    # Work on one small ROI; the opaque arm and shirt plates can be full-resolution paintings.
    region = np.s_[y:b, x:r]
    source = body[region]
    if span < 14 or min(source.shape[:2]) < 8:
        return None
    size = body.shape[1::-1]
    coverage = np.zeros(source.shape[:2], np.uint8)
    sources = [(clothes, idx) for idx in (1, 2, 3, 4, 5)]
    sources.extend((sleeves or limbs, idx) for idx in ((1, 2) if sleeves else (3, 4)))
    for directory, idx in sources:
        if (directory / f"layer{idx}.png").is_file():
            level = read_pass(directory, idx, size)[region][..., 3]
            np.maximum(coverage, level, out=coverage)
    face_alpha = face[..., 3] > 180
    coords_y, coords_x = np.nonzero(face_alpha)
    top = int(coords_y.min())
    height = chin - top
    mid = np.median(coords_x)
    swatch = face[
        max(0, top + round(0.24 * height)) : chin - round(0.19 * height),
        max(0, round(mid - 0.22 * span)) : min(size[0], round(mid + 0.22 * span)),
    ]
    samples = swatch[..., :3][swatch[..., 3] > 210]
    if samples.shape[0] < 10:
        return None
    lab = cv2.cvtColor(source[..., :3].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    skin = cv2.cvtColor(
        samples[:: max(1, len(samples) // 8000), None].astype(np.float32) / 255, cv2.COLOR_RGB2LAB
    ).reshape(-1, 3)
    skin = skin[np.argsort(skin[:, 0])]
    palette = [np.median(chunk, axis=0) for chunk in np.array_split(skin, 7) if len(chunk)]
    # Brightness changes appreciably along a painterly throat. Chromatic distance is more
    # discriminative and is sampled from this face, including dark or non-human skin tones.
    distances = np.minimum.reduce(
        [
            ((lab[..., 0] - p[0]) * 0.46) ** 2
            + (lab[..., 1] - p[1]) ** 2
            + (lab[..., 2] - p[2]) ** 2
            for p in palette
        ]
    )
    bare = (distances < 18**2) & (source[..., 3] > 165) & (coverage < 60)
    yy, xx = np.indices(bare.shape)
    center = mid - x
    central = (
        (yy + y > chin - 0.08 * span)
        & (yy + y < chin + 1.03 * span)
        & (abs(xx - center) < 0.63 * span)
    )
    if (bare & central).sum() < max(50, 0.08 * span**2):
        return None
    radius = max(2, round(span * 0.045))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    closed = cv2.morphologyEx(bare.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    count, labels, stat, _ = cv2.connectedComponentsWithStats(closed)
    keep = [
        i
        for i in range(1, count)
        if stat[i, cv2.CC_STAT_AREA] > 0.022 * span**2 and (central & (labels == i)).any()
    ]
    if not keep:
        return None
    support = np.isin(labels, keep)
    return shape, source, coverage, (bare & support), support


def _signature(body):
    return hashlib.sha256(memoryview(np.ascontiguousarray(body))).hexdigest()


async def prepare_upper_torso(provider, work, limbs, clothes, sleeves=None):
    """Order just the occluded underpaint if a refinement actually lost exposed skin."""
    with Image.open(work / "canvas.png") as canvas:
        size = canvas.size
    body, face = (read_pass(work / "macro", i, size) for i in (2, 3))
    face, _ = split_jaw(separate_ear_drops(face)[0])
    evidence = _missing_skin(body, face, clothes, limbs, sleeves)
    if evidence is None:
        return None
    (box, _, _), *_ = evidence
    dest = work / "art_refinements" / "upper_torso"
    dest.mkdir(parents=True, exist_ok=True)
    digest = _signature(body)
    with (dest / ".paint.lock").open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(0.35)
        record = dest / "registration.json"
        if record.is_file() and (dest / "underpaint.png").is_file():
            old = json.loads(record.read_bytes())
            if old.get("source_rgba_sha256") == digest and tuple(old.get("box", ())) == box:
                return dest
        with tempfile.TemporaryDirectory(dir=dest) as temporary:
            tmp = Path(temporary)
            Image.fromarray(body).crop(box).save(tmp / "reference.png")
            await provider.edit_expression(
                tmp / "reference.png", GENERIC_PROMPT, tmp / "underpaint.png", size="2K"
            )
            (tmp / "registration.json").write_text(
                json.dumps(
                    {
                        "source_rgba_sha256": digest,
                        "canvas": size,
                        "box": box,
                        "prompt": GENERIC_PROMPT,
                    },
                    indent=2,
                )
            )
            for name in ("reference.png", "underpaint.png", "registration.json"):
                (tmp / name).replace(dest / name)
    return dest


def recover_torso(body, face, clothes, limbs, sleeves=None, artist=None, *, reference=None):
    evidence = _missing_skin(body, face, clothes, limbs, sleeves)
    if evidence is None:
        return None
    ((x, y, r, b), span, chin), source, coverage, bare, support = evidence
    dist = cv2.distanceTransform((~bare).astype(np.uint8), cv2.DIST_L2, 5)
    backing = None
    if artist and (artist / "underpaint.png").is_file():
        reg = json.loads((artist / "registration.json").read_bytes())
        if (
            reg["source_rgba_sha256"] == _signature(body)
            and list(body.shape[1::-1]) == reg["canvas"]
        ):
            # Removing earrings or splitting the jaw can change the face bbox. Place the
            # specialist's result at its recorded locations, not in a newly calculated bbox.
            box = tuple(reg["box"])
            aligned = Image.new("RGBA", body.shape[1::-1])
            with Image.open(artist / "underpaint.png") as image:
                drawn = image.convert("RGBA").resize(
                    (box[2] - box[0], box[3] - box[1]), Image.Resampling.LANCZOS
                )
            aligned.paste(drawn, box[:2])
            candidate = np.asarray(aligned.crop((x, y, r, b)))
            if np.mean(candidate[..., 3][bare] > 140) > 0.75:
                backing = candidate.copy()
    if backing is None:
        # Keep the approved visible pigmentation. Fill only nearby hidden pigment, holding
        # its local illumination; the optional registered artist plate replaces this backing.
        support = binary_fill_holes(support)
        radius = max(2, round(span * 0.12))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
        support = cv2.dilate(support.astype(np.uint8), kernel).astype(bool) & (source[..., 3] > 60)
        fill = (support & ~bare).astype(np.uint8)
        backing = source.copy()
        backing[..., :3] = cv2.inpaint(
            source[..., :3], fill, max(2, round(span * 0.035)), cv2.INPAINT_TELEA
        )
        backing[..., 3] = np.where(support, source[..., 3], 0)
        method = "registered_body_and_local_fill"
    else:
        method = "registered_artist_and_body"
    yy, _ = np.indices(bare.shape)
    support_radius = np.where(yy + y < chin + 0.13 * span, 0.45 * span, 0.20 * span)
    alpha = np.where(dist <= support_radius, backing[..., 3], 0)
    # Artist silhouette is authoritative under the former collar. Use registered macro
    # texture on *visible skin* only; dark chain outlines must not become permanent skin.
    delta = np.abs(source[..., :3].astype(float) - backing[..., :3]).max(axis=2)
    copy = bare & ((delta < 38) | (alpha < 200))
    backing[copy] = source[copy]
    backing[..., 3] = np.maximum(alpha, np.where(copy, source[..., 3], 0))
    backing[backing[..., 3] == 0] = 0
    join = round(chin + 0.29 * span)
    upper = backing.copy()
    upper[yy + y >= join] = 0
    lower = backing.copy()
    lower[(yy + y < join) & ((yy + y < join - 0.13 * span) | (lower[..., 3] < 244))] = 0
    neck, chest = np.zeros_like(body), np.zeros_like(body)
    neck[y:b, x:r] = upper
    chest[y:b, x:r] = lower
    covered = np.maximum(upper[..., 3], lower[..., 3]) > 110
    proof = {
        "method": method,
        "source_rgba_sha256": _signature(body),
        "box": [x, y, r, b],
        "neck_chest_join_y": join,
        "missing_visible_skin_pixels": int(bare.sum()),
        "recovered_visible_skin_fraction": round(float(np.mean(covered[bare])), 5),
        "skin_covered_by_costume_pixels": int(((coverage > 128) & covered).sum()),
        "visible_original_surface_pixels": int(copy.sum()),
    }
    if reference is not None:
        # These points were already exposed in the approved painting, which lets QA
        # detect a hole even if the layer itself subsequently disappears on assembly.
        ref = reference[y:b, x:r]
        match = np.abs(ref[..., :3].astype(np.int16) - source[..., :3]).max(2) <= 15
        anchors = bare & match & (ref[..., 3] > 240) & (source[..., 3] > 240)
        rows, cols = np.nonzero(anchors)
        if rows.size:
            sample = np.linspace(0, rows.size - 1, min(400, rows.size), dtype=int)
            proof["visible_source_xy"] = np.column_stack(
                (cols[sample] + x, rows[sample] + y)
            ).tolist()
    return neck, chest, proof
