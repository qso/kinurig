"""Register an original arm drawing to the character's existing shoulder and neutral rig."""

import asyncio
import fcntl
import hashlib
import json

import cv2
import numpy as np
from PIL import Image

from ..models.schemas import ArmGestureSpec, LayoutManifest
from ..packaging.layout_manifest import write_layout_manifest
from ..pipeline import write_json


def _request(reference, cache, spec):
    spec = ArmGestureSpec.model_validate(spec)
    source = hashlib.sha256(reference.convert("RGBA").tobytes()).hexdigest()
    key = hashlib.sha256((source + spec.model_dump_json()).encode()).hexdigest()[:20]
    return spec, source, cache / "poses/arm_gestures" / spec.id / key


def _alpha_plate(raw):
    im = np.asarray(raw.convert("RGBA")).copy()
    opaque = im[..., 3] > 48
    n, components, stats, _ = cv2.connectedComponentsWithStats(opaque.astype(np.uint8))
    if n < 2 or opaque.mean() > 0.88:
        raise ValueError("替换臂需要完整的透明肩臂和手部素材")
    largest = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    mask = cv2.dilate((components == largest).astype(np.uint8), np.ones((9, 9), np.uint8))
    im[mask == 0] = 0
    return Image.fromarray(im)


def _infer_landmarks(sprite, side):
    """Infer pins in the shoulder-down/elbow-out/palm-up composition requested from the artist."""
    a = np.asarray(sprite.getchannel("A"))
    ys, xs = np.nonzero(a > 96)
    left, right = xs.min(), xs.max()
    top, bottom = ys.min(), ys.max()
    w, h = right - left, bottom - top
    u, v = (xs - left) / max(1, w), (ys - top) / max(1, h)
    if side == "right":
        u = 1 - u

    def pin(sx, sy, rx, ry):
        region = (abs(u - sx) < rx) & (abs(v - sy) < ry)
        if region.sum() < 8:
            raise ValueError("无法定位替换手臂挂点，可通过 register_arm_art 交回肩、肘、腕、掌四点")
        return [
            float(np.median(xs[region]) / sprite.width),
            float(np.median(ys[region]) / sprite.height),
        ]

    return {
        "shoulder": pin(0.12, 0.08, 0.17, 0.055),
        "elbow": pin(0.41, 0.87, 0.13, 0.09),
        "wrist": pin(0.74, 0.47, 0.065, 0.065),
        "palm": pin(0.90, 0.26, 0.095, 0.08),
    }


def register_arm_art(
    reference, cache, spec, sprite_path, *, anchors=None, hand_mask=None, artist="artist"
):
    """Import an artist's transparent shoulder-to-fingertip sprite, optional same-size wrist matte and normalized pins."""
    spec, source, folder = _request(reference, cache, spec)
    folder.mkdir(parents=True, exist_ok=True)
    with Image.open(sprite_path) as raw:
        sprite = _alpha_plate(raw)
    anchors = anchors or _infer_landmarks(sprite, spec.side)
    for key in ("shoulder", "elbow", "wrist", "palm"):
        point = np.asarray(anchors.get(key), dtype=float)
        if (
            point.shape != (2,)
            or not np.isfinite(point).all()
            or np.any(point < 0)
            or np.any(point > 1)
        ):
            raise ValueError("替换手臂挂点无效 " + key)
    from ..generation import _save_preview

    _save_preview(sprite, folder / "sprite.png")
    if hand_mask:
        with Image.open(hand_mask) as mask:
            if mask.size != sprite.size:
                raise ValueError("手部蒙版与替换件画布尺寸不同")
            _save_preview(mask.convert("L"), folder / "hand-mask.png")
    elif (folder / "hand-mask.png").exists():
        (folder / "hand-mask.png").unlink()
    meta = {
        "version": 1,
        "source_rgba_sha256": source,
        "spec": spec.model_dump(),
        "canvas": list(reference.size),
        "artist": artist,
        "anchors": anchors,
        "sprite_rgba_sha256": hashlib.sha256(sprite.tobytes()).hexdigest(),
    }
    write_json(folder / "art.json", meta)
    return folder


async def prepare_arm_gesture(provider, reference, cache, spec):
    spec, _, folder = _request(reference, cache, spec)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".prepare.lock").open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(0.5)
        if (folder / "art.json").is_file() and (folder / "sprite.png").is_file():
            return folder
        source = folder / "reference.png"
        reference.save(source)
        view = "RIGHT" if spec.side == "left" else "LEFT"
        inner = "LEFT" if spec.side == "left" else "RIGHT"
        instruction = (
            f"Produce one transparent Live2D replacement sprite from the character's anatomical {spec.side} arm, "
            f"on the viewer's {view}. Draw only her shoulder cap through elbow, forearm, wrist, and complete hand. "
            f"Use a clean V-shaped silhouette: shoulder near the upper {inner}, elbow near the lower middle, "
            f"palm near the upper {view}. Match the full illustration's anatomy, skin shadows, outfit, "
            "shoulder fabric, ornaments, wristband and finger shape. Isolate the complete contiguous shoulder-to-fingertips "
            "sprite on transparency. Keep face, torso and other arm off the sprite. No words or labels. "
            + spec.prompt
        )
        target = folder / "painted.png"
        if not target.is_file():
            await provider.edit_expression(source, instruction, target, size="2K")
        return register_arm_art(reference, cache, spec, target, artist=type(provider).__name__)


def _neutral_arm(layout, folder, side):
    def is_limb(row):
        tags = set(row.tags)
        return (
            not row.reference
            and not row.variant
            and side in tags
            and bool({"arm", "hand", "handwear"} & tags)
        )

    rows = [row for row in layout.layers if is_limb(row)]
    if not rows:
        raise ValueError("替换姿势需要已分离的同侧手臂 " + side)
    plate = Image.new("RGBA", (layout.canvas.width, layout.canvas.height))
    for row in rows:
        r = row.rect
        with Image.open(folder / row.image.path) as im:
            tile = im.convert("RGBA").resize(
                (round(r.width), round(r.height)), Image.Resampling.LANCZOS
            )
        plate.alpha_composite(tile, (round(r.left), round(r.top)))
    ys, xs = np.nonzero(np.asarray(plate.getchannel("A")) > 128)
    if len(xs) < 24:
        raise ValueError("中性手臂缺少可配准像素")
    lo, hi = np.quantile(ys, [0.0005, 0.9995])

    def center(f):
        y = lo + (hi - lo) * f
        strip = abs(ys - y) < max(2, (hi - lo) * 0.016)
        if not strip.any():
            raise ValueError("中性臂的肩肘需要连续的有效轮廓")
        return np.array([float(np.median(xs[strip])), y])

    return rows, plate, center(0.055), center(0.445)


def append_arm_gesture(layout_path, art_dir, spec):
    spec = ArmGestureSpec.model_validate(spec)
    folder = layout_path.parent
    doc = LayoutManifest.model_validate_json(layout_path.read_bytes())
    meta = json.loads((art_dir / "art.json").read_bytes())
    ref = next((row for row in doc.layers if row.reference), None)
    if (
        not ref
        or meta["spec"] != spec.model_dump()
        or meta["canvas"] != [doc.canvas.width, doc.canvas.height]
    ):
        raise ValueError("手势和当前原画设计不匹配")
    with Image.open(folder / ref.image.path) as image:
        if (
            hashlib.sha256(image.convert("RGBA").tobytes()).hexdigest()
            != meta["source_rgba_sha256"]
        ):
            raise ValueError("手势挂点对应另一版原画")
    packet_path = folder / "pose-packs.json"
    packet = (
        json.loads(packet_path.read_bytes())
        if packet_path.is_file()
        else {"version": 1, "packs": {}}
    )
    prior = packet["packs"].get(spec.id)
    if prior:
        owner = prior["pose_parameter"]
        replacement = {prior["arm"], prior["hand"]}
        neutral = set(prior["neutral"])
        rows_by_id = {row.id: row for row in doc.layers}

        def registered(key, state):
            row = rows_by_id.get(key)
            return (
                row is not None
                and row.variant is not None
                and row.variant.type == "switch"
                and row.variant.parameter == owner
                and row.variant.switch_id == state
                and (folder / row.image.path).is_file()
            )

        complete = all(registered(key, 1) for key in replacement) and all(
            registered(key, 0) for key in neutral
        )
        if complete:
            if prior.get("sprite_sha256") == meta["sprite_rgba_sha256"]:
                return prior
            raise ValueError("同名手势图稿已变化，请从中性分层重新合并")
        # Artwork and the layout can be restacked before the packet is rewritten.
        # Restore only this gesture's switch so a retry keeps other authored poses.
        doc.layers = [
            row
            for row in doc.layers
            if not (row.id in replacement and row.variant and row.variant.parameter == owner)
        ]
        for key in neutral:
            row = rows_by_id.get(key)
            if row and row.variant and row.variant.parameter == owner:
                row.variant = None
    rows, base, shoulder, elbow = _neutral_arm(doc, folder, spec.side)
    with Image.open(art_dir / "sprite.png") as image:
        sprite = image.convert("RGBA")
    if hashlib.sha256(sprite.tobytes()).hexdigest() != meta["sprite_rgba_sha256"]:
        raise ValueError("手势图稿改变后需要重新登记肩肘腕")
    pins = {k: np.asarray(v) * sprite.size for k, v in meta["anchors"].items()}
    original = pins["elbow"] - pins["shoulder"]
    dest = elbow - shoulder
    scale = np.linalg.norm(dest) / np.linalg.norm(original)
    if not np.isfinite(scale) or not 0.015 < scale < 15:
        raise ValueError("手势肩肘标注或尺度异常")
    angle = np.degrees(np.arctan2(original[1], original[0]) - np.arctan2(dest[1], dest[0]))
    transform = cv2.getRotationMatrix2D(tuple(pins["shoulder"]), float(angle), float(scale))
    transform[:, 2] += shoulder - pins["shoulder"]
    inverse = tuple(cv2.invertAffineTransform(transform).ravel())

    def warp(im):
        return im.transform(base.size, Image.Transform.AFFINE, inverse, Image.Resampling.BICUBIC)

    fore = pins["palm"] - pins["wrist"]
    fore /= max(1, np.linalg.norm(fore))
    y, x = np.ogrid[: sprite.height, : sprite.width]
    distance = (x - pins["wrist"][0]) * fore[0] + (y - pins["wrist"][1]) * fore[1]
    if (art_dir / "hand-mask.png").is_file():
        with Image.open(art_dir / "hand-mask.png") as mask:
            hand = np.asarray(mask.convert("L")) >= 128
    else:
        hand = distance >= 0
    rgb = np.asarray(sprite)

    def piece(mask):
        im = rgb.copy()
        im[~mask] = 0
        return warp(Image.fromarray(im))

    # Extend the wrist a little under the cuff for its keyed rotation. The
    # hand covers this underlap in the resting pose.
    wrist_guard = max(2, round(sprite.height * 0.012))
    arm = piece(
        cv2.dilate((~hand).astype(np.uint8), np.ones((wrist_guard, wrist_guard), np.uint8)) > 0
    )
    hand_art = piece(hand)
    # Preserve the neutral shoulder's line, skin and jewelry where it meets the
    # neck and bodice. Transition between drawings below the shoulder cap.
    cy = np.arange(base.height)[:, None]
    span = max(12, elbow[1] - shoulder[1])
    mix = np.clip((cy - shoulder[1] - 0.10 * span) / (0.13 * span), 0, 1)
    fade = np.broadcast_to(np.rint(mix * 255).astype(np.uint8), base.size[::-1]).copy()
    arm = Image.composite(arm, base, Image.fromarray(fade))
    title = "".join(piece.capitalize() for piece in spec.id.split("_"))
    pose = "ParamPose" + title
    entries = doc.model_dump(exclude_none=True)
    ids = {r.id for r in rows}
    group = "Body/Poses/" + title
    for row in entries["layers"]:
        if row.get("id") in ids:
            row["variant"] = {"type": "switch", "parameter": pose, "switch_id": 0}
    insertion = max(i for i, l in enumerate(entries["layers"]) if l.get("id") in ids) + 1

    def add(kind, image, index):
        box = image.getchannel("A").getbbox()
        if not box:
            raise ValueError("替换手势没有有效的 " + kind)
        tile = image.crop(box)
        key = "pose_" + spec.id + "_" + kind
        rel = "parts/" + key + ".png"
        tile.save(folder / rel)
        entries["layers"].insert(
            index,
            {
                "id": key,
                "name": spec.label + " " + kind,
                "group": group,
                "tags": ["top"],
                "variant": {"type": "switch", "parameter": pose, "switch_id": 1},
                "rect": {"left": box[0], "top": box[1], "width": tile.width, "height": tile.height},
                "image": {"path": rel, "width": tile.width, "height": tile.height},
            },
        )
        return key

    arm_id = add("arm", arm, insertion)
    hand_id = add("hand", hand_art, len(entries["layers"]))
    pivot = transform[:, :2] @ pins["wrist"] + transform[:, 2]
    material = {
        "kind": "arm_gesture",
        "id": spec.id,
        "label": spec.label,
        "side": spec.side,
        "neutral": [r.id for r in rows],
        "arm": arm_id,
        "hand": hand_id,
        "pose_parameter": pose,
        "wrist_parameter": "Param" + title + "Wrist",
        "wrist_pivot": pivot.tolist(),
        "shoulder": shoulder.tolist(),
        "sprite_sha256": meta["sprite_rgba_sha256"],
        "registration_scale": float(scale),
        "registration_degrees": float(angle),
    }
    packet["packs"][spec.id] = material
    write_layout_manifest(LayoutManifest.model_validate(entries), layout_path)
    write_json(packet_path, packet)
    return material
