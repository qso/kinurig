"""Register painted rear plates and split flowing locks with an artist's occlusion map."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from ..models.schemas import LayoutLayer
from ..packaging.psd_builder import visible_in_neutral_pose
from ..pipeline import import_layout
from .anatomy import read_pass


def _plate(root, row, size):
    r = row["rect"]
    xy = tuple(round(r[k]) for k in ("left", "top"))
    wh = tuple(round(r[k]) for k in ("width", "height"))
    canvas = Image.new("RGBA", size)
    with Image.open(root / row["image"]["path"]) as im:
        canvas.alpha_composite(im.convert("RGBA").resize(wh, Image.Resampling.LANCZOS), xy)
    return canvas


def _registered(paints, neutral, covered):
    # Hidden pixels have no colour constraint. Never punch the foreground
    # silhouette through a complete plate or copy a foreground lock onto it.
    h, w = neutral.shape[:2]
    remaining = np.ones((h, w), np.float32)
    target = neutral[..., 3] / np.float32(255)
    raw = np.stack([a[..., 3] for a in paints])
    union = raw.max(axis=0)
    iou = np.count_nonzero((union > 64) & (target > 0.25)) / max(
        1, np.count_nonzero((union > 64) | (target > 0.25))
    )
    if iou < 0.88:
        raise ValueError(f"后发底画未对位，原轮廓交并比 {iou:.3f}")
    # Only the uppermost material owns the exposed ink. Keep complete lower
    # plates inside overlaps and restore the earlier colour at visible edges.
    owner = (len(paints) - 1) - (raw[::-1] > 90).argmax(axis=0)
    thin = union <= 90
    owner[thin] = raw.argmax(axis=0)[thin]
    empty = (union == 0) & (target > 0)
    if empty.any():
        near = distance_transform_edt(union == 0, return_distances=False, return_indices=True)
        owner[empty] = owner[tuple(near[:, empty])]
    guard = covered >= 249
    for i in reversed(range(len(paints))):
        a = paints[i]
        top = (owner == i) & ~guard
        exposed = top & (target > 0)
        # Extend the *lighting residual* only, never a strand silhouette.
        # This avoids the sharp hue border left by a moving sleeve or cheek.
        known = (exposed & (target > 0.93) & (raw[i] > 235)).astype(np.float32)
        diff = neutral[..., :3].astype(np.float32) - a[..., :3]
        known[np.max(abs(diff), axis=2) > 112] = 0

        def blur(x):
            return cv2.GaussianBlur(x, (0, 0), 9)

        weight = blur(known)
        rgb = a[..., :3].astype(np.float32) + blur(known[..., None] * diff) / np.maximum(
            weight[..., None], 0.07
        )
        a[..., :3] = np.clip(np.rint(rgb), 0, 255)
        # Never imprint a buried accessory's edge or a second opaque silhouette
        # onto the backing. Ease the handover where opaque art hides the plate.
        a[exposed, :3] = neutral[exposed, :3]
        a[top, 3] = neutral[top, 3]
        a[(~guard) & ((owner < i) | ((owner > i) & (target < 1))), 3] = 0
        remaining *= 1 - a[..., 3] / np.float32(255)
        a[a[..., 3] == 0] = 0
    return {
        "raw_iou": round(iou, 5),
        "protected_pixels": int((guard & (union > 64)).sum()),
        "visible_alpha_error": int(
            np.rint(np.max(np.where(guard, 0, abs(1 - remaining - target))) * 255)
        ),
    }


def _lock(parent, outline, margin, passages):
    """Cut a variable width painted lock, continuing the under-edge only into its overlap."""
    from .motion_plan import overlap_profile

    alpha = parent[..., 3]
    gate = np.zeros_like(alpha)
    cv2.fillPoly(gate, [np.rint(outline).astype(np.int32)], 255)
    core = (alpha > 24) & (gate > 0)
    count, lab, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8))
    if count < 2:
        raise ValueError("发缕选区没有覆盖颜料")
    areas = stats[1:, cv2.CC_STAT_AREA]
    main = lab == (1 + areas.argmax())
    if main.sum() < 60:
        raise ValueError("发缕面积过小，需复查导线")
    selected = gate > 0
    # Small disconnected islands created at the boundary belong to the
    # moving curl, rather than remaining in mid-air on the donor layer.
    _, pieces, measures, _ = cv2.connectedComponentsWithStats(
        ((~selected) & (alpha > 18)).astype(np.uint8)
    )
    fragments = measures[:, cv2.CC_STAT_AREA] < max(32, main.sum() * 0.28)
    fragments[0] = False
    near_cut = cv2.dilate(selected.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    fragments &= np.isin(np.arange(len(fragments)), np.unique(pieces[near_cut]))
    selected |= cv2.dilate(fragments[pieces].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    # Keep the main connected ribbon. Leave secondary curls on the
    # underlying sheet. Rejoin explicitly traced underpasses before the
    # next cut, using only the hidden area beneath this opaque lock.
    selected &= alpha > 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(selected & (alpha > 48)))
    if count > 2:
        major = labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
        selected &= cv2.dilate(np.uint8(major), np.ones((5, 5), np.uint8)) > 0
    picked = np.where(selected[..., None], parent, 0)
    donor = (~selected) & (alpha >= 240)
    if not donor.any():
        raise ValueError("发束切分后没有底层可用")
    dist, nearest = distance_transform_edt(~donor, return_indices=True)
    # Never grow the original silhouette. Source-over is exact at opaque
    # edges, subpixel outside contours remain exclusively on the moving tip.
    # A cut tip may have much more leverage than its short seam at the
    # crown. The actual movement budget follows the length of this lock.
    profile = overlap_profile(selected, "lock") if margin is None else margin
    overlap = selected & (alpha == 255) & (dist <= profile)
    # Stop overlap on the outside edge. A nearby curl separated by air
    # cannot supply a hidden backing across a transparent gap.
    front = donor.astype(np.uint8)
    for _ in range(int(np.max(profile))):
        front = cv2.dilate(front, np.ones((3, 3), np.uint8)) & (alpha > 200)
    overlap &= front > 0
    for passage in passages:
        bridge = np.zeros_like(alpha)
        cv2.fillPoly(bridge, [np.asarray(passage, np.int32)], 255)
        tunnel = (bridge > 0) & selected & (alpha == 255)
        if not tunnel.any() or dist[tunnel].max() > 3 * np.max(profile):
            raise ValueError("交叉处超出局部补边范围，请提供独立底画")
        overlap |= tunnel
    parent[selected] = 0
    # Interpolate the seam from neighbouring material, with the original fringe
    # alpha supplying an absolute bound on all new coverage.
    parent[overlap] = parent[tuple(nearest[:, overlap])]
    parent[overlap, 3] = 255
    if overlap.any():
        # Blend across the Voronoi boundary in the hidden strip only.
        # All samples are opaque material on the same underlying lock.
        src = parent[..., :3].astype(np.float32)
        opa = (parent[..., 3] == 255).astype(np.float32)
        smear = cv2.GaussianBlur(src * opa[..., None], (0, 0), 1.7)
        weight = cv2.GaussianBlur(opa, (0, 0), 1.7)
        parent[overlap, :3] = np.rint(smear[overlap] / weight[overlap, None]).clip(0, 255)
    return picked, int(overlap.sum())


def _outline(points, key):
    try:
        outline = np.array(points, float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} 的发缕或交叉轮廓需为二维坐标") from exc
    if (
        outline.ndim != 2
        or outline.shape[1] != 2
        or len(outline) < 3
        or not np.isfinite(outline).all()
        or np.max(np.abs(outline)) > 1e7
        or cv2.contourArea(outline.astype(np.float32)) < 1
    ):
        raise ValueError(f"{key} 的发缕或交叉轮廓无效")
    return outline


def split_flow(manifest: Path, plan_file: Path, plates: Path, out: Path):
    """Build a new layout from reviewed, registered coverage guides. Never overwrite its source."""
    spec = json.loads(plan_file.read_bytes())
    if spec.get("format") == "rear-locks":
        spec = spec["plan"]
    if spec.get("version") != 1 or not spec.get("plates"):
        raise ValueError("需要有完整底画的后发分缕方案 v1")
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if digest != spec["manifest_sha256"]:
        raise ValueError("后发导线对应另一版原画，请重新定位")
    if out.exists():
        raise FileExistsError(out)
    layout = import_layout(manifest, out)
    doc = json.loads(layout.read_bytes())
    rows = doc["layers"]
    size = tuple(doc["canvas"][k] for k in ("width", "height"))
    cfg = spec["plates"]
    start = next((i for i, r in enumerate(rows) if r.get("id") == cfg[0].get("parent")), None)
    if start is None or start + len(cfg) > len(rows):
        raise ValueError("分缕方案中的后发父层缺失，请重新核对图层 ID 和绘制顺序")
    sources = rows[start : start + len(cfg)]
    if any(
        not p.get("parent")
        or row.get("id") != p["parent"]
        or p.get("role") != "mantle"
        or not {"hair", "back"} <= set(row["tags"])
        or row.get("variant")
        or row.get("opacity", 1) != 1
        or not row.get("visible", True)
        for row, p in zip(sources, cfg, strict=True)
    ):
        raise ValueError("需要按绘制顺序连续排列的静态后发父层")
    neutral = Image.new("RGBA", size)
    cover = Image.new("RGBA", size)
    for row in sources:
        neutral.alpha_composite(_plate(out, row, size))
    for row in rows[start + len(cfg) :]:
        if (
            not row.get("reference")
            and visible_in_neutral_pose(LayoutLayer.model_validate(row))
            and row.get("opacity", 1) == 1
        ):
            cover.alpha_composite(_plate(out, row, size))
    x, y, w, h = spec["region"]
    if not (0 <= x < x + w <= size[0] and 0 <= y < y + h <= size[1]):
        raise ValueError("后发选区越界")
    box = (x, y, x + w, y + h)
    region = np.s_[y : y + h, x : x + w]
    if (
        np.asarray(neutral.getchannel("A")).sum()
        != np.asarray(neutral.crop(box).getchannel("A")).sum()
    ):
        raise ValueError("选区没有包含全部后发")
    art = []
    for p in cfg:
        idx = int(p["plate"])
        if hashlib.sha256((plates / f"layer{idx}.png").read_bytes()).hexdigest() != p["sha256"]:
            raise ValueError("底画指纹变化，请复核")
        art.append(read_pass(plates, idx, size, semantic_tag="hair_fibres")[region].copy())
    report = _registered(
        art, np.array(neutral.crop(box)), np.array(cover.crop(box).getchannel("A"))
    )
    ids = {r.get("id") for r in rows}
    result = []
    guide = {
        "format": "rear-locks",
        "version": 1,
        "plan": spec,
        "registration": report,
        "layers": {},
    }

    def add(source, key, a, data, extra):
        n, groups, stats, _ = cv2.connectedComponentsWithStats(np.uint8(a[..., 3] > 64))
        if n < 2:
            raise ValueError(f"{key} 后发层无有效颜料")
        sizes = stats[1:, cv2.CC_STAT_AREA]
        core = groups == 1 + sizes.argmax()
        if sizes.sum() - sizes.max() > max(40, 0.01 * sizes.max()):
            raise ValueError(f"{key} 存在分离发段，请先补齐遮挡下的连接")
        # No stray ink from an adjacent, independently moving curl.
        removed = (cv2.dilate(core.astype(np.uint8), np.ones((7, 7), np.uint8)) == 0) & (
            a[..., 3] > 0
        )
        a[removed] = 0
        bounds = Image.fromarray(a).getbbox()
        if not bounds:
            raise ValueError(f"后发层为空 {key}")
        l, t, r, b = bounds
        file = f"parts/flow-{len(result):03d}.png"
        row = dict(
            source,
            id=key,
            name=key,
            rect={"left": l + x, "top": t + y, "width": r - l, "height": b - t},
            image={"path": file, "width": r - l, "height": b - t},
        )
        if source["id"] != key:
            row["group"] = "Hair/Rear/Locks/SwingHair"
            if data.get("side") in ("right", "left"):
                row["tags"] = ["hair", "back", "side", data["side"]]
        layer = LayoutLayer.model_validate(row)
        Image.fromarray(a[t:b, l:r]).save(out / file)
        result.append(row)
        guide["layers"][layer.id] = {
            "parent": source["id"],
            "length": b - t,
            "role": data.get("role", "lock"),
            "removed_fringe_pixels": int(removed.sum()),
            "underlap_pixels": extra,
            "label": data["label"],
        }

    for source, p, a in zip(sources, cfg, art, strict=True):
        cuts = []
        for lock in p["locks"]:
            key = lock.get("id")
            if not isinstance(key, str) or not key.strip() or key in ids:
                raise ValueError("空白或重复的发缕 ID")
            if lock.get("role", "lock") not in ("lock", "curl"):
                raise ValueError(f"{key} 的发缕类型应为 lock 或 curl")
            ids.add(key)
            outline = _outline(lock.get("polygon"), key)
            passages = lock.get("underpasses", [])
            if not isinstance(passages, list):
                raise TypeError(f"{key} 的交叉轮廓需为多边形列表")
            cut, overlap = _lock(a, outline, None, [_outline(p, key) for p in passages])
            cuts.append((source, lock["id"], cut, lock, overlap))
        add(source, source["id"], a, p, 0)
        for item in reversed(cuts):
            add(*item)
    rows[start : start + len(cfg)] = result
    layout.write_text(json.dumps(doc, ensure_ascii=False, indent=2))
    from .hair_ownership import resolve_ownership

    resolve_ownership(layout, result, guide)
    # Check the full composite over both mattes after removing islands.
    from ..qa.split_fidelity import compare_paint

    stack = Image.new("RGBA", size)
    for layer in result:
        stack.alpha_composite(_plate(out, layer, size))
    neutral.alpha_composite(cover)
    stack.alpha_composite(cover)
    report["restack"] = compare_paint(neutral, stack)
    if report["restack"]["pixels_over_20"] > max(20, round(0.001 * w * h)):
        raise ValueError("发缕修订改变了可见轮廓，请重新检查")
    (out / "hair-flow.json").write_text(json.dumps(guide, ensure_ascii=False, indent=2))
    return layout


def guide_template(manifest: Path, plates: Path, mapping: list[str], out: Path):
    """Prepare aligned full-canvas plate previews without inferring hidden crossings."""
    from ..packaging.layout_manifest import validate_layout_manifest_on_disk

    m, errors = validate_layout_manifest_on_disk(manifest)
    if errors:
        raise ValueError("；".join(errors))
    if out.exists():
        raise FileExistsError(out)
    entries = {r.id: r for r in m.layers if not r.reference and r.id}
    size = m.canvas.width, m.canvas.height
    cfg = {
        "version": 1,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "region": [0, 0, *size],
        "plates": [],
    }
    previews = []
    for pair in mapping:
        parent, index = pair.rsplit("=", 1)
        if parent not in entries or not {"hair", "back"} <= set(entries[parent].tags):
            raise ValueError(f"{parent} 没有对应后发图层")
        idx = int(index)
        path = plates / f"layer{idx}.png"
        plate = read_pass(plates, idx, size, semantic_tag="hair_fibres")
        previews.append((idx, Image.fromarray(plate)))
        cfg["plates"].append(
            {
                "parent": parent,
                "label": entries[parent].name,
                "role": "mantle",
                "plate": idx,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "locks": [],
            }
        )
    out.mkdir(parents=True)
    for idx, preview in previews:
        preview.save(out / f"guide-{idx}.png")
    plan = out / "plan.json"
    plan.write_text(json.dumps(cfg, ensure_ascii=False, indent=2))
    return plan
