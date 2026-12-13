"""Lift painted nose volume from the clean face while preserving the neutral composite."""

import os
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from PIL import Image

from ..models.schemas import LayoutImageRef, LayoutLayer, LayoutRect


def separate_nose(manifest, folder, foreground=None):
    """Use bilateral eye and mouth landmarks; keep flat, hidden or already separated noses intact."""
    visible = [
        row for row in manifest.layers if row.visible and not row.reference and not row.variant
    ]
    if any("nose" in row.tags or row.id == "nose" for row in manifest.layers):
        return False
    face = next((row for row in visible if set(row.tags) == {"face"}), None)
    lip = next((row for row in visible if {"mouth", "closed"} <= set(row.tags)), None)
    eyes = [
        next((row for row in visible if {"eye", "white", side} <= set(row.tags)), None)
        for side in ("left", "right")
    ]
    if not face or not lip or not all(eyes):
        return False

    def center(row):
        box = row.rect
        return np.array([box.left + box.width / 2, box.top + box.height / 2])

    a, b = map(center, eyes)
    eye = (a + b) / 2
    mouth = center(lip)
    gap = abs(a[0] - b[0])
    if (
        gap < 8
        or abs(a[1] - b[1]) > gap * 0.25
        or abs(mouth[0] - eye[0]) > gap * 0.35
        or not 0.29 * gap < mouth[1] - eye[1] < 1.9 * gap
    ):
        return False
    origin = np.array([face.rect.left, face.rect.top])
    density = np.array([face.image.width / face.rect.width, face.image.height / face.rect.height])
    center_on_face = ((eye * 0.51 + mouth * 0.49) - origin) * density
    radii = np.array([gap * 0.22, min(gap * 0.31, (mouth[1] - eye[1]) * 0.39)]) * density
    if np.min(radii) < 3:
        return False
    lo = np.floor(center_on_face - radii - 2).astype(int)
    hi = np.ceil(center_on_face + radii + 3).astype(int)
    if min(lo) < 0 or np.any(hi >= [face.image.width, face.image.height]):
        return False
    with Image.open(folder / face.image.path) as image:
        source = np.array(image.convert("RGBA"))
    region = np.s_[lo[1] : hi[1], lo[0] : hi[0]]
    tile = source[region].copy()
    x, y = center_on_face - lo
    yy, xx = np.ogrid[: tile.shape[0], : tile.shape[1]]
    distance = np.hypot((xx - x) / radii[0], (yy - y) / radii[1])
    inside = distance < 1
    if np.mean(tile[..., 3][inside] >= 250) < 0.99:
        return False
    # Reconstruct the skin under the ridge from its perimeter. Relative pigment contrast
    # determines coverage so an empty skin patch never becomes a movable painted disc.
    rgb = tile[..., :3].copy()
    skin = cv2.inpaint(
        rgb, (inside * 255).astype("uint8"), max(2.0, min(radii) * 0.32), cv2.INPAINT_NS
    )
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    clean = cv2.cvtColor(skin, cv2.COLOR_RGB2LAB).astype(np.float32)
    contrast = np.linalg.norm(lab - clean, axis=2)
    pigment = (contrast > 15) & (distance < 0.83)
    if np.count_nonzero(pigment) < max(6, inside.sum() * 0.015):
        # A graphic nose is sometimes a tiny, continuous pen stroke. Require
        # a high-contrast connected core close to the optical axis, not just
        # scattered compression noise or a diffuse blush gradient.
        core = pigment & (np.abs(xx - x) < radii[0] * 0.33)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8))
        if len(stats) < 2:
            return False
        mark = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
        if stats[mark, cv2.CC_STAT_AREA] < max(4, inside.sum() * 0.003) or (
            contrast[labels == mark].max() < 22
        ):
            return False
        # Keep the local tip highlight but leave the surrounding skin intact.
        distance = cv2.distanceTransform((labels != mark).astype("uint8"), cv2.DIST_L2, 5)
        distance /= max(4, min(radii) * 0.47)
        inside = distance < 1
        skin = cv2.inpaint(rgb, inside.astype("uint8"), 2, cv2.INPAINT_NS)
        contrast = np.linalg.norm(lab - cv2.cvtColor(skin, cv2.COLOR_RGB2LAB), axis=2)
        pigment = labels == mark
    if foreground is not None:
        cx = np.rint((lo[0] + xx) / density[0] + origin[0]).astype(int)
        cy = np.rint((lo[1] + yy) / density[1] + origin[1]).astype(int)
        overlap = foreground[
            cy.clip(0, foreground.shape[0] - 1), cx.clip(0, foreground.shape[1] - 1)
        ]
        if np.mean(overlap[pigment] > 64) > 0.25:
            return False
    # Clean even the faint ridge from the underpainting. Alpha on the detached
    # layer only needs to carry the painted difference from that skin.
    feather = (np.clip((1 - distance) / 0.20, 0, 1) * (tile[..., 3] == 255))[..., None]
    under = np.rint(rgb * (1 - feather) + skin * feather).astype("uint8")
    delta = rgb.astype(float) - under
    required = np.max(
        np.maximum(delta / np.maximum(255.0 - under, 1), -delta / np.maximum(under, 1)), axis=2
    )
    alpha = np.maximum(required, feather[..., 0] * np.clip(contrast / 12, 0, 1))
    alpha = np.ceil(alpha * 255).clip(0, 255).astype("uint8")
    lifted = (
        np.rint(under + delta / np.maximum(alpha[..., None] / 255, 1 / 255))
        .clip(0, 255)
        .astype("uint8")
    )
    nose = Image.fromarray(np.dstack((lifted, alpha)))
    clean_tile = tile.copy()
    clean_tile[..., :3] = under
    recomposed = np.asarray(Image.alpha_composite(Image.fromarray(clean_tile), nose))
    error = int(np.max(np.abs(recomposed.astype(np.int16) - tile.astype(np.int16))))
    if error > 1:
        return False
    box = nose.getchannel("A").getbbox()
    if not box:
        return False
    nose = nose.crop(box)
    source[region] = clean_tile
    nose_path = "parts/nose-volume.png"
    clean_path = "parts/face-under-nose.png"
    if any(row.image.path in (nose_path, clean_path) for row in manifest.layers):
        return False
    rect = LayoutRect(
        left=face.rect.left + (lo[0] + box[0]) / density[0],
        top=face.rect.top + (lo[1] + box[1]) / density[1],
        width=nose.width / density[0],
        height=nose.height / density[1],
    )
    entry = LayoutLayer(
        id="nose",
        name="Nose",
        group=face.group,
        tags=["nose"],
        rect=rect,
        image=LayoutImageRef(path=nose_path, width=nose.width, height=nose.height),
    )
    # Keep the input face intact until both child rasters are durable. Retrying
    # assembly over an interrupted staging folder starts with the original paint.
    (folder / "parts").mkdir(exist_ok=True)
    for path, image in ((nose_path, nose), (clean_path, Image.fromarray(source))):
        with NamedTemporaryFile(dir=folder / "parts", suffix=".png", delete=False) as tmp:
            image.save(tmp, "PNG")
        os.replace(tmp.name, folder / path)
    face.image.path = clean_path
    manifest.layers.insert(manifest.layers.index(face) + 1, entry)
    return {
        "layer": entry.id,
        "neutral_rgba_max_delta": error,
        "measured_pixels": int(inside.sum()),
    }
