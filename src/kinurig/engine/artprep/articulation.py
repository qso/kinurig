"""Decide where anatomical motion needs independent paint.

Long bare arms use measured bends and wrist constrictions. Knees in a
continuous leg keep their original surface. A fitted bodice needs two
reviewed seam curves, because colour alone cannot distinguish trim from a
load-bearing seam. All traces are in the *same* coordinate system as the PSD.
"""

import hashlib
import itertools

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree


def _partition(ink, distances, widths):
    """A short overlap in opaque paint, alpha-complementary at the outline."""
    remaining = ink[..., 3].astype(float)
    for d, w in zip(distances, widths, strict=True):
        f = np.clip((w - d) / (2 * w), 0, 1)
        top = np.rint(remaining * f * f * (3.0 - 2.0 * f))
        yield top.astype(np.uint8)
        # Keep some clean paint *behind* the seam as well as the blend.
        remaining = np.where(
            top >= 255,
            255 * (d >= -w * 1.35),
            np.rint((remaining - top) * 255 / np.maximum(1, 255 - top)),
        )
    yield remaining.astype(np.uint8)


def _write_parts(dest, layer, ink, masks, pieces, materials, labels, ids):
    rect = layer["rect"]
    source = layer["id"]
    sx, sy = rect["width"] / ink.shape[1], rect["height"] / ink.shape[0]
    result = []
    proof = Image.new("L", (ink.shape[1], ink.shape[0]))
    for n, (alpha, (name, group, label, material)) in enumerate(zip(masks, pieces, strict=True)):
        if name != source and name in ids:
            raise ValueError(f"关节分层 ID 冲突 {name}")
        ids.add(name)
        box = Image.fromarray(alpha).getbbox()
        if not box or np.count_nonzero(alpha > 96) < 10:
            raise ValueError(f"关节分层 {name} 缺少实体绘面")
        l, t, r, b = box
        image = ink[t:b, l:r].copy()
        image[..., 3] = alpha[t:b, l:r]
        image[image[..., 3] == 0] = 0
        file = "parts/joint-" + hashlib.sha256(source.encode()).hexdigest()[:16] + f"-{n}.png"
        if (dest / file).exists():
            raise ValueError("关节分层已存在，请从未分段的绘面生成")
        Image.fromarray(image).save(dest / file)
        row = dict(
            layer,
            id=name,
            name=name,
            group=group,
            image={"path": file, "width": r - l, "height": b - t},
            rect={
                "left": rect["left"] + sx * l,
                "top": rect["top"] + sy * t,
                "width": sx * (r - l),
                "height": sy * (b - t),
            },
        )
        result.append(row)
        labels[name] = label
        materials[name] = material
        proof.paste(255, (0, 0, ink.shape[1], ink.shape[0]), Image.fromarray(alpha))
    err = int(np.abs(np.asarray(proof).astype(int) - ink[..., 3]).max())
    if err > 1:
        raise ValueError(f"{source} 分段后透明度误差超过一个色阶")
    return result, err


def _pixels(layer, folder):
    with Image.open(folder / layer["image"]["path"]) as im:
        return np.array(im.convert("RGBA"))


def _grid(layer, ink):
    rect = layer["rect"]
    h, w = ink.shape[:2]
    x = rect["left"] + (np.arange(w) + 0.5) * rect["width"] / w
    y = rect["top"] + (np.arange(h) + 0.5) * rect["height"] / h
    return x[None, :], y[:, None]


def _arm(layer, folder, anchor):
    from ..rigging.arm_anchors import _limb_centerline

    path = _limb_centerline(layer, folder, anchor, trace=True)
    if path is None:
        return None
    pts, radii = path
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    length = distance[-1]
    # Incomplete limbs, broad sleeves and detached hands require a reviewed cut.
    if length < 85 or length < 8 * np.median(radii):
        return None
    grid = np.linspace(0.0, 1.0, 241)
    line = np.stack([np.interp(grid, distance / length, comp) for comp in pts.T], axis=1)
    line = gaussian_filter1d(line, 2.1, axis=0)
    span = gaussian_filter1d(np.interp(grid, distance / length, 2 * radii), 2.3)

    def narrow(near, low, high):
        cost = span / np.median(span) + 0.08 * ((grid - near) / (0.5 * (high - low))) ** 2
        return int(np.argmin(np.where((grid >= low) & (grid <= high), cost, np.inf)))

    elbow = narrow(0.395, 0.32, 0.49)
    wrist = narrow(0.735, 0.655, 0.81)
    if min(span[elbow], span[wrist]) < 4 or span[wrist] > span[elbow] * 1.21:
        return None
    if np.max(span[wrist + 3 :]) < 1.08 * span[wrist]:
        return None
    points = line[[13, elbow, wrist, 235]]
    if any(np.linalg.norm(b - a) < 0.095 * length for a, b in itertools.pairwise(points)):
        return None
    widths = span[[elbow, wrist]]
    # Measure signed distance in the tangent direction of each joint.
    # On bent arms use the nearest path station outside the joint window.
    ink = _pixels(layer, folder)
    x, y = _grid(layer, ink)
    yy, xx = np.nonzero(ink[..., 3])
    samples = np.stack([x[0, xx], y[yy, 0]], 1)
    _, nearest = cKDTree(line).query(samples)
    distances = []
    for idx, width in zip((elbow, wrist), widths, strict=True):
        direction = line[idx + 10] - line[idx - 10]
        norm = np.linalg.norm(direction)
        if norm < 0.025 * length:
            return None
        projected = (samples - line[idx]) @ (direction / norm)
        along = (nearest - idx) * length / 240
        values = np.where(np.abs(along) < 1.1 * width, projected, along)
        dist = np.zeros(ink.shape[:2], float)
        dist[yy, xx] = values
        distances.append(dist)
    half = np.clip(0.275 * widths, 2.0, 0.032 * length)
    return (
        ink,
        {
            "anchors_px": points.round(3).tolist(),
            "joint_widths_px": widths.round(3).tolist(),
            "blend_px": (2 * half).round(3).tolist(),
            "path_px": line[::6].round(3).tolist(),
            "stations": grid[[elbow, wrist]].round(5).tolist(),
        },
        _partition(ink, distances, half),
    )


def _bodice(layer, folder, plan, canvas):
    ink = _pixels(layer, folder)
    x, y = _grid(layer, ink)
    size = np.array([canvas["width"], canvas["height"]])
    curves = []
    for field in ("upper", "lower"):
        line = np.asarray(plan[field], float)
        if (
            line.ndim != 2
            or line.shape[1] != 2
            or len(line) < 2
            or not np.all(np.diff(line[:, 0]) > 0)
            or not np.all((line >= 0) & (line <= 1))
        ):
            raise ValueError("胸衣接缝需要自左向右的归一化标线")
        px = line * size
        curves.append(np.interp(x, px[:, 0], px[:, 1]))
    height = float(np.median(curves[1] - curves[0]))
    if (curves[1] - curves[0]).min() < max(8, height * 0.36):
        raise ValueError("胸衣接缝过窄或相交")
    half = max(2.0, height * 0.089)
    return (
        ink,
        {
            "upper_px": (np.array(plan["upper"]) * size).round(3).tolist(),
            "lower_px": (np.array(plan["lower"]) * size).round(3).tolist(),
            "blend_px": round(2 * half, 3),
        },
        _partition(ink, [y - c for c in curves], [half, half]),
    )


def articulate(plan, layers, folder, materials, labels, canvas):
    """Input and output stacks run from front to back."""
    result = {"arms": {}, "legs": {}, "review": []}
    ids = {r["id"] for r in layers}

    def eligible(row):
        return (
            row.get("visible", True)
            and not row.get("variant")
            and row.get("opacity", 1) == 1
            and not row.get("reference")
        )

    if plan.get("arms", "auto") not in {"auto", "keep"}:
        raise ValueError("上肢分段策略需要 auto 或 keep")
    candidates = [r for r in layers if eligible(r)]
    anchor = next(
        (
            [
                r["rect"]["left"] + r["rect"]["width"] / 2,
                r["rect"]["top"] + 0.9 * r["rect"]["height"],
            ]
            for r in candidates
            if "neck" in r["tags"] and "accessory" not in r["tags"]
        ),
        [canvas["width"] / 2, canvas["height"] * 0.18],
    )
    chest = plan.get("bodice", {})
    if chest and (
        chest["layer"] in chest.get("attachments", [])
        or len(set(chest.get("attachments", []))) != len(chest.get("attachments", []))
    ):
        raise ValueError("胸衣附件与主画层不能重复")
    if chest and not {chest["layer"], *chest.get("attachments", [])} <= {
        r["id"] for r in candidates
    }:
        raise ValueError("胸衣方案缺少原始画层或附件")
    output = []
    for layer in layers:
        key = layer["id"]
        tags = set(layer["tags"])
        side = next((s for s in ("left", "right") if s in tags), None)
        suffix = "角色左" if side == "left" else "角色右"
        if not eligible(layer):
            output.append(layer)
            continue
        if key == chest.get("layer"):
            if "top" not in tags or materials.get(key) != "fitted":
                raise ValueError("胸衣标线应位于贴身上装")
            ink, record, masks = _bodice(layer, folder, chest, canvas)
            waist_group = "Body/Clothes/Waist"
            pieces = [
                (key + "_yoke", "Body/Clothes/Yoke", "肩颈与领口", "fitted"),
                (key + "_bust", "Body/Bust/FittedPanel", "胸衣 · 主面", "fitted"),
                (key, waist_group, "腰封 · 贴身衣片", "fitted"),
            ]
            rows, err = _write_parts(folder, layer, ink, masks, pieces, materials, labels, ids)
            # The bodice is the topmost layer over its short tucked seams.
            output.extend([rows[1], rows[0], rows[2]])
            result["bust"] = dict(
                record,
                layer=key + "_bust",
                waist=key,
                yoke=key + "_yoke",
                attachments=chest.get("attachments", []),
                max_alpha_error=err,
            )
            continue
        if key in chest.get("attachments", []):
            layer = dict(layer, group="Body/Bust/" + layer["group"].rsplit("/", 1)[-1])
        if side and "leg" in tags and not tags & {"accessory", "rigid"}:
            # Keep the knee continuous when the skin crosses both bones.
            leg = [r for r in candidates if {side, "leg"} <= set(r["tags"])]
            if len(leg) == 1:
                labels.setdefault(key, "大腿与小腿 · " + suffix)
                result["legs"][side] = {"layer": key, "kind": "continuous"}
        if side and "foot" in tags:
            labels.setdefault(key, "脚踝与鞋 · " + suffix)
        if side and "arm" in tags and plan.get("arms", "auto") == "auto":
            same = [r for r in candidates if {side, "arm"} <= set(r["tags"])]
            if (
                len(same) == 1
                and materials.get(key) in ("skin", None)
                and not tags & {"accessory", "rigid", "sleeve"}
            ):
                found = _arm(layer, folder, anchor)
                if found is not None:
                    ink, record, masks = found
                    group = "Body/Arms/" + side.capitalize()
                    pieces = [
                        (key, group, "上臂 · " + suffix, "skin"),
                        (key + "_fore", group, "前臂 · " + suffix, "skin"),
                        (key + "_hand", group, "手掌与手指 · " + suffix, "skin"),
                    ]
                    rows, err = _write_parts(
                        folder, layer, ink, masks, pieces, materials, labels, ids
                    )
                    output.extend(rows)
                    result["arms"][side] = dict(
                        record, layers=[r["id"] for r in rows], max_alpha_error=err
                    )
                    continue
                result["review"].append({"layer": key, "reason": "肘腕或手掌轮廓不明确，保留原画"})
        output.append(layer)
    layers[:] = output
    result["receipts"] = {}
    for row in output:
        k = row["id"]
        if any(k in g["layers"] for g in result["arms"].values()) or k in {
            chest.get("layer"),
            str(chest.get("layer")) + "_bust",
            str(chest.get("layer")) + "_yoke",
            *chest.get("attachments", []),
            *[g["layer"] for g in result["legs"].values()],
        }:
            result["receipts"][k] = {
                "rect": row["rect"],
                "rgba_sha256": hashlib.sha256(_pixels(row, folder).tobytes()).hexdigest(),
            }
    return result
