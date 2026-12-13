"""Retain the approved eye makeup, wisps and fine jewelry over a moving, clean face."""

import asyncio
import fcntl
import hashlib
import tempfile
from pathlib import Path

PLATES = [
    "all remaining painted head and surrounding hair EXCEPT the items on layers 2-4. Preserve the facial volumes.",
    "ONLY the very fine, wispy hair strands and baby hairs lying across the exposed forehead, brows and cheeks. Exclude the solid main hairstyle, eyebrows, eyelashes, makeup, beads and all skin. Exact original brush strokes, transparency outside.",
    "ONLY the fine jewelry chain and jewel touching the exposed forehead BETWEEN the hairline and the eyebrows, if present. Preserve every fine line, small jewel and original position. Exclude the crown, earrings, other hair ornaments, skin, hair, eyebrows, nose and makeup. Empty transparent layer if absent.",
    "ONLY the facial SKIN PAINT around both eyes, forehead and upper cheeks including original mauve/rose eye shadow and under-eye blush gradients as they are painted. A smooth skin patch continuing underneath eyelids. Remove irises, eye whites, ink eyelashes, eyebrows, hair, necklaces and forehead jewelry; keep all original skin tones and gradients. No drawn eyes. No neck or clothing.",
]


async def prepare_face_finish(provider, head, work):
    signature = hashlib.sha256(head.read_bytes() + "".join(PLATES).encode()).hexdigest()[:20]
    root = work / "face_finish"
    root.mkdir(exist_ok=True)
    folder = root / signature
    with (root / (signature + ".lock")).open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(0.4)
        if not folder.is_dir():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                dest = Path(tmp) / "pass"
                dest.mkdir()
                await provider.decompose_layers(
                    head, PLATES, dest, "paint", "2K", optional_indices={1, 2}
                )
                dest.rename(folder)
        return folder


def _geometry(layout):
    face = next((l for l in layout.layers if l.id == "face" and "face" in l.tags), None)
    eyes = [l for l in layout.layers if {"eye", "white"} <= set(l.tags) and not l.variant]
    if not face or len(eyes) != 2:
        return None
    fx, fy, fw, fh = (
        round(v) for v in (face.rect.left, face.rect.top, face.rect.width, face.rect.height)
    )
    if (
        min(fw, fh) < 32
        or fx < 0
        or fy < 0
        or fx + fw > layout.canvas.width
        or fy + fh > layout.canvas.height
    ):
        return None
    centers = [
        (l.rect.left + l.rect.width * 0.5 - fx, l.rect.top + l.rect.height * 0.5 - fy) for l in eyes
    ]
    gap = abs(centers[1][0] - centers[0][0])
    if gap < 6:
        return None
    return (
        face,
        (fx, fy, fw, fh),
        sum(p[0] for p in centers) / 2,
        sum(p[1] for p in centers) / 2,
        gap,
    )


def _tile(layer, root, box):
    from PIL import Image

    x, y, w, h = box
    r = layer.rect
    px, py, pw, ph = (round(v) for v in (r.left, r.top, r.width, r.height))
    tile = Image.new("RGBA", (w, h))
    if px + pw > x and py + ph > y and px < x + w and py < y + h and min(pw, ph) > 0:
        with Image.open(root / layer.image.path) as src:
            tile.alpha_composite(
                src.convert("RGBA").resize((pw, ph), Image.Resampling.LANCZOS), (px - x, py - y)
            )
    return tile


def _make_layer(layout, root, name, label, group, tags, paint, origin):
    from PIL import Image

    from ..models.schemas import LayoutLayer

    tile = Image.fromarray(paint)
    bounds = tile.getchannel("A").getbbox()
    if not bounds:
        return False
    l, t, r, b = bounds
    part = tile.crop(bounds)
    file = "parts/" + name + ".png"
    part.save(root / file)
    row = LayoutLayer(
        id=name,
        name=label,
        group=group,
        tags=tags,
        image={"path": file, "width": r - l, "height": b - t},
        rect={"left": origin[0] + l, "top": origin[1] + t, "width": r - l, "height": b - t},
    )
    layout.layers.append(row)
    return True


def _skin_inputs(manifest):
    import cv2
    import numpy as np

    from ..models.schemas import LayoutManifest
    from ..packaging.psd_builder import visible_in_neutral_pose

    layout = LayoutManifest.model_validate_json(manifest.read_bytes())
    geometry = _geometry(layout)
    if geometry is None:
        return None
    face, box, cx, cy, gap = geometry
    root = manifest.parent
    original = next((l for l in layout.layers if l.reference), None)
    if not original:
        return None
    raw = np.array(_tile(original, root, box))
    skin = np.array(_tile(face, root, box))
    h, w = skin.shape[:2]
    features = np.zeros((h, w), np.uint8)
    over = np.zeros_like(features)
    for layer in layout.layers[layout.layers.index(face) + 1 :]:
        if layer.reference or not visible_in_neutral_pose(layer) or layer.opacity < 0.05:
            continue
        tags = set(layer.tags)
        alpha = np.asarray(_tile(layer, root, box).getchannel("A"))
        if tags & {"eye", "brow", "mouth", "nose", "teeth", "tongue"}:
            features = np.maximum(features, alpha)
        else:
            over = np.maximum(over, alpha)
    yy, xx = np.ogrid[:h, :w]
    # Protect the visible aperture plus a small dilation; keep the makeup around it.
    guard = max(2, round(gap * 0.053)) * 2 + 1
    features = cv2.dilate(features, np.ones((guard, guard), np.uint8))
    inside = (skin[..., 3] > 240) & (raw[..., 3] > 240)
    forehead = (
        inside
        & (over < 30)
        & (features < 30)
        & (np.abs(xx - cx) < 0.48 * gap)
        & (yy < cy - gap * 0.20)
        & (yy > cy - 1.23 * gap)
    )
    return layout, face, box, cx, cy, gap, raw, skin, features, over, inside, forehead


def needs_face_finish(manifest):
    import cv2
    import numpy as np

    args = _skin_inputs(manifest)
    if not args:
        return False
    _, _, _, _, _, gap, raw, skin, _, _, _, forehead = args
    rgb = raw[..., :3].astype(np.float32)
    base = skin[..., :3].astype(np.float32)
    radius = max(1.5, gap * 0.035)
    detail = np.max(
        np.abs(
            (rgb - cv2.GaussianBlur(rgb, (0, 0), radius))
            - (base - cv2.GaussianBlur(base, (0, 0), radius))
        ),
        axis=2,
    )
    if np.count_nonzero(forehead & (detail > 15)) > max(14, gap * 0.5):
        return True
    # A bare forehead can be faithful while the two lash/eyebrow sprites still
    # lose their painted silhouette. Use the same visibility-aware measure as QA.
    from ..qa.visual_qa import audit_layout

    with tempfile.TemporaryDirectory() as review:
        audit = audit_layout(manifest, Path(review), 0)
    eyes = audit["visible_region_match"].get("eyes_and_brows", {})
    return eyes.get("visible_pixels", 0) >= 40 and eyes["match_pct"] < 85.0


def restore_face_finish(manifest, *, plates=None, head_box=None):
    import cv2
    import numpy as np
    from PIL import Image

    from ..packaging.layout_manifest import write_layout_manifest

    args = _skin_inputs(manifest)
    if not args:
        return {}
    layout, face, box, cx, cy, gap, raw, skin, features, over, inside, forehead = args
    if any(l.id in {"forehead_wisps", "forehead_jewel"} for l in layout.layers):
        return {}
    root = manifest.parent
    x, y, w, h = box
    yy, xx = np.ogrid[:h, :w]
    rgb = raw[..., :3].astype(np.float32)
    base = skin[..., :3].astype(np.float32)
    donor = base.copy()
    proposals = {}
    if plates and head_box:
        hx, hy, side = head_box
        for i in (1, 2, 3):
            with Image.open(plates / f"paint{i}.png") as src:
                tile = src.convert("RGBA").resize((side, side), Image.Resampling.LANCZOS)
                plate = np.asarray(tile.crop((x - hx, y - hy, x + w - hx, y + h - hy)))
            if i == 3:
                valid = (plate[..., 3] > 235) & (
                    np.max(np.abs(plate[..., :3] - base), axis=2) < 110
                )
                donor[valid] = plate[..., :3][valid]
            else:
                proposals[i] = plate
    # Estimate unpainted skin behind eyes, jewelry and separate hair from the nearby
    # source complexion. Never transfer the approved eye or brow into its skin underlay.
    source_lab = cv2.cvtColor(raw[..., :3], cv2.COLOR_RGB2LAB).astype(float)
    bare_lab = cv2.cvtColor(donor.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(float)
    delta = source_lab - bare_lab
    skin_colour = (delta[..., 0] > -54) & (np.linalg.norm(delta[..., 1:], axis=2) < 29)
    visible = inside & (over < 20) & (features < 12) & skin_colour
    orbital = (yy > cy - 0.55 * gap) & (yy < cy + 0.59 * gap) & (np.abs(xx - cx) < 1.12 * gap)
    # Normalized convolution carries a soft eyeshadow under the mobile eyelids.
    # Iris and brow ink cannot contribute to that color estimate.
    votes = (visible & orbital).astype(np.float32)
    sigma = max(2, gap * 0.042)
    weight = cv2.GaussianBlur(votes, (0, 0), sigma)
    delta_rgb = cv2.GaussianBlur((rgb - base) * votes[..., None], (0, 0), sigma) / np.maximum(
        0.05, weight[..., None]
    )
    makeup = np.clip(base + delta_rgb, 0, 255)
    mix = np.clip((weight - 0.10) / 0.50, 0, 1) * orbital * inside
    socket = np.exp(-(((yy - cy) / (gap * 0.34)) ** 4)) * np.maximum.reduce(
        [
            np.broadcast_to(np.exp(-(((xx - (cx - gap * 0.50)) / (gap * 0.43)) ** 4)), (h, w)),
            np.broadcast_to(np.exp(-(((xx - (cx + gap * 0.50)) / (gap * 0.43)) ** 4)), (h, w)),
        ]
    )
    substrate = base + (donor - base) * (socket * inside)[..., None]
    revised = substrate + (makeup - substrate) * (mix * (1 - socket * 0.75))[..., None]
    material_guard = np.zeros((h, w), np.uint8)
    proof = {}
    for idx, id_, title, group, tags in (
        (
            2,
            "forehead_jewel",
            "额心饰链",
            "Head/Accessories/PinnedAccessory",
            ["headwear", "accessory"],
        ),
        (1, "forehead_wisps", "额侧碎发", "Hair/Front", ["hair", "front"]),
    ):
        if idx not in proposals:
            continue
        p = proposals[idx]
        support = cv2.dilate((p[..., 3] > 25).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        region = (
            inside & (over < 80) & (features < 12) & (yy < cy + (0.45 if idx == 1 else -0.17) * gap)
        )
        if idx == 2:
            region &= np.abs(xx - cx) < 0.65 * gap
        high = np.max(np.abs(rgb - donor), axis=2)
        detail = np.max(np.abs(rgb - cv2.GaussianBlur(rgb, (0, 0), max(1.4, gap * 0.03))), axis=2)
        marks = (
            region & support & (high > 17) & ((detail > 5) | (high > 39)) & (material_guard == 0)
        )
        if marks.sum() < max(5, gap * 0.12) or marks.sum() > 0.20 * np.count_nonzero(inside):
            continue
        # Use the model plate for localization and the approved drawing for visible paint.
        a = np.clip((high - 10) / 20, 0, 1) * marks
        color = donor + (rgb - donor) / np.maximum(a[..., None], 0.01)
        rgba = np.dstack(
            (np.clip(np.rint(color), 0, 255).astype(np.uint8), np.rint(a * 255).astype(np.uint8))
        )
        if _make_layer(layout, root, id_, title, group, tags, rgba, (x, y)):
            proof[id_] = int(marks.sum())
        material_guard[cv2.dilate(marks.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0] = 255
    # Preserve the author's continuous cheek and orbital paint. Smoothly feather
    # into the original specialist plate where moving pieces expose new skin.
    safe = visible & (material_guard == 0) & ((orbital) | (forehead))
    dist = cv2.distanceTransform(safe.astype(np.uint8), cv2.DIST_L2, 5)
    blend = np.clip(dist / max(1.5, gap * 0.025), 0, 1)
    revised += (rgb - revised) * blend[..., None]
    revised[material_guard != 0] = donor[material_guard != 0]
    if not np.any(blend):
        return {}
    with Image.open(root / face.image.path) as src:
        out = src.convert("RGBA")
    rgb_native = Image.fromarray(np.clip(np.rint(revised), 0, 255).astype(np.uint8)).resize(
        out.size, Image.Resampling.BICUBIC
    )
    rgb_native.putalpha(out.getchannel("A"))
    rgb_native.save(root / face.image.path)
    write_layout_manifest(layout, manifest)
    proof["skin_pixels"] = int(np.count_nonzero(blend))
    return proof


def refine_fringe_edges(manifest):
    """Matte cheek and brow flyaways against the finished skin, brows and eyes.

    The specialist's segmentation supplies strand ownership. The approved painting
    supplies color where a strand actually separates from the clean moving face.
    """
    import cv2
    import numpy as np
    from PIL import Image

    from ..models.schemas import LayoutManifest
    from ..packaging.psd_builder import visible_in_neutral_pose

    layout = LayoutManifest.model_validate_json(manifest.read_bytes())
    geometry = _geometry(layout)
    if not geometry or not any(layer.id == "forehead_wisps" for layer in layout.layers):
        return {}
    face, box, _, cy, gap = geometry
    root = manifest.parent
    x, y, w, h = box
    source = next((layer for layer in layout.layers if layer.reference), None)
    if not source:
        return {}
    scale = min(1.0, 960 / max(w, h))
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    scale_x, scale_y = w / box[2], h / box[3]
    cy, gap = cy * scale_y, gap * scale_x

    def sample(layer):
        tile = _tile(layer, root, box)
        return tile if tile.size == (w, h) else tile.resize((w, h), Image.Resampling.LANCZOS)

    target = np.asarray(sample(source), dtype=np.float32)[..., :3]
    below = Image.new("RGBA", (w, h))
    objects = np.zeros((h, w), np.float32)
    facial_ink = np.zeros_like(objects)
    strands, tiles = [], []
    for layer in layout.layers:
        if layer.reference or not visible_in_neutral_pose(layer):
            continue
        tile = sample(layer)
        if not tile.getbbox():
            continue
        if {"hair", "front"} <= set(layer.tags):
            strands.append(layer)
            tiles.append(np.asarray(tile))
            continue
        below.alpha_composite(tile)
        alpha = np.asarray(tile.getchannel("A"), dtype=np.float32) / 255
        if strands:
            objects = np.maximum(objects, alpha)
        if {"eye", "brow"} & set(layer.tags):
            facial_ink = np.maximum(facial_ink, alpha)
    if not strands:
        return {}
    alphas = np.stack([tile[..., 3] for tile in tiles]).astype(np.float32) / 255
    transmission = np.ones((h, w), np.float32)
    exposed = np.empty_like(alphas)
    color_sum = np.zeros((h, w, 3), np.float32)
    for i in reversed(range(len(strands))):
        exposed[i] = alphas[i] * transmission
        color_sum += exposed[i][..., None] * tiles[i][..., :3]
        transmission *= 1 - alphas[i]
    opacity = 1 - transmission
    hair = color_sum / np.maximum(opacity[..., None], 0.01)
    base = np.asarray(below, dtype=np.float32)[..., :3]
    seeds = (
        (opacity > 0.8)
        & (objects < 0.05)
        & (np.max(abs(hair - target), axis=2) < 35)
        & (np.max(abs(base - target), axis=2) > 40)
    )
    if not seeds.any():
        return {}
    distance, nearest = cv2.distanceTransformWithLabels(
        (~seeds).astype("uint8"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    colors = np.empty((nearest.max() + 1, 3), np.float32)
    colors[nearest[seeds]] = target[seeds]
    fiber = cv2.GaussianBlur(colors[nearest], (0, 0), 1.2)
    direction = fiber - base
    contrast = np.sum(direction * direction, axis=2)
    matte = np.clip(np.sum((target - base) * direction, axis=2) / np.maximum(1, contrast), 0, 1)
    residual = np.max(abs(base + matte[..., None] * direction - target), axis=2)
    edge = cv2.distanceTransform((opacity < 0.08).astype("uint8"), cv2.DIST_L2, 5)
    skin = np.asarray(sample(face).getchannel("A"))
    rows = np.arange(h)[:, None]
    before = opacity[..., None] * hair + transmission[..., None] * base
    region = (
        (skin > 204)
        & (objects < 0.10)
        & (distance < gap * 0.32)
        & (contrast > 35**2)
        & (rows < cy + gap * 0.35)
        & (rows > cy - gap * 1.2)
        & (edge <= max(1, gap * 0.055))
        & ((residual < 30) | (matte > 0.9))
        & ((facial_ink < 0.28) | (opacity > 0.16))
        & ((opacity < 0.98) | (np.max(abs(before - target), axis=2) > 8))
    )
    if not region.any():
        return {}
    # Keep any fully hidden, originally painted backing lock under the visible one.
    weight = np.stack([cv2.GaussianBlur(a, (0, 0), 0.9) for a in exposed])
    owner = weight.argmax(axis=0)
    recovered = base + (target - base) / np.maximum(matte[..., None], 0.025)
    fiber_rgb = np.uint8(np.clip(np.clip(recovered, fiber - 38, fiber + 38), 0, 255).round())
    result = {}
    for i, layer in enumerate(strands):
        visible = exposed[i] > 0.05 * alphas[i]
        change = region & ((owner == i) | visible) & ((alphas[i] > 0.01) | (matte > 0.02))
        if not change.any():
            continue
        alpha = np.uint8(np.rint(255 * matte * (owner == i)))
        patch = Image.fromarray(np.dstack((fiber_rgb, alpha)))
        mask = Image.fromarray(np.uint8(change) * 255)
        rect = layer.rect
        with Image.open(root / layer.image.path) as file:
            native = file.convert("RGBA")
        sx, sy = native.width / rect.width, native.height / rect.height
        # Map the face crop back to the actual layer's pixel density, including
        # high-resolution eyes and imported fractional registration coordinates.
        transform = (
            scale_x / sx,
            0,
            (rect.left - x) * scale_x,
            0,
            scale_y / sy,
            (rect.top - y) * scale_y,
        )
        detail = patch.transform(
            native.size, Image.Transform.AFFINE, transform, Image.Resampling.BICUBIC
        )
        affected = mask.transform(
            native.size, Image.Transform.AFFINE, transform, Image.Resampling.BILINEAR
        )
        if affected.getbbox():
            native.paste(detail, (0, 0), affected)
            native.save(root / layer.image.path)
            result[layer.id] = int(change.sum())
    return result
