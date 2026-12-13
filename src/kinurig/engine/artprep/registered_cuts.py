"""Lift registered costume details and hair tips, keeping paint beneath each movable part."""

import json

import cv2
import numpy as np
from PIL import Image, ImageChops
from scipy.ndimage import distance_transform_edt

from ..qa.split_fidelity import compare_paint


def _split_ear(part, cut):
    """Separate paint beyond a registered cheek edge, with a small hidden ear root."""
    height, width = part.shape[:2]
    if cut.get("image_side") not in ("left", "right"):
        raise ValueError("耳朵选区须标明原图的左侧或右侧")
    edge = np.asarray(cut["cheek_edge"], dtype=float)
    if edge.ndim != 2 or edge.shape[1] != 2 or len(edge) < 2 or not np.all(np.diff(edge[:, 1]) > 0):
        raise ValueError("脸侧轮廓点须按 y 坐标递增")
    ys, xs = np.ogrid[:height, :width]
    cheek_x = np.interp(ys[:, 0], edge[:, 1], edge[:, 0])[:, None]
    inward = xs - cheek_x if cut["image_side"] == "left" else cheek_x - xs
    band = (ys >= edge[0, 1]) & (ys <= edge[-1, 1])
    alpha = part[..., 3].astype(float) / 255
    skin = np.where(band, alpha * np.clip(inward + 0.5, 0, 1), alpha)
    ear = np.divide(alpha - skin, 1 - skin, out=np.zeros_like(skin), where=skin < 1)
    ear[(skin == 1) & band & (inward < 4)] = 1
    base, loose = part.copy(), part.copy()
    base[..., 3], loose[..., 3] = np.rint(skin * 255), np.rint(ear * 255)
    return base, loose


def _cut_mask(shape, cut):
    height, width = shape
    mask = np.zeros((height, width), np.uint8)
    if "ellipse" in cut:
        x, y, rx, ry = cut["ellipse"]
        cv2.ellipse(
            mask,
            (round(x * 16), round(y * 16)),
            (round(rx * 16), round(ry * 16)),
            0,
            0,
            360,
            255,
            -1,
            cv2.LINE_AA,
            4,
        )
    else:
        contours = cut["contours"] if "contours" in cut else [cut["polygon"]]
        points = [np.rint(np.asarray(ring) * 16).astype(np.int32) for ring in contours]
        cv2.fillPoly(mask, points, 255, cv2.LINE_AA, shift=4)
    return mask


def _underpaint(part, mask, slope=None, *, blocked=None):
    height, width = mask.shape
    alpha = part[..., 3] / 255
    inside = (mask > 0) & (alpha > 0)
    # Only the remaining material can donate colour. Nearby moving pieces
    # (including previously lifted ones) are not evidence of the substrate.
    if blocked is not None:
        inside |= blocked
    outside = (alpha > 0.25) & ~inside
    if not outside.any():
        raise ValueError("选区未留下可采样的底画，请提供独立分层")
    # Extend surrounding cloth/hair colour across the transparent margin before
    # filling. Otherwise detached tips can expose a dark halo at the silhouette.
    nearest = distance_transform_edt(~outside, return_distances=False, return_indices=True)
    source = part[..., :3][tuple(nearest)]
    fill = cv2.dilate(inside.astype(np.uint8), np.ones((3, 3), np.uint8))
    clean = cv2.inpaint(source, fill, 3, cv2.INPAINT_TELEA)
    # Follow a garment seam underneath the lifted decoration. Interpolating
    # along the seam continues both edges of a striped collar across a cord.
    if slope is not None:
        yy, xx = np.where(fill > 0)
        samples, distances, found = [], [], []
        for sign in (-1, 1):
            step = np.ones_like(yy)
            for _ in range(height):
                y = yy + sign * step
                x = xx + np.rint(sign * step * slope).astype(int)
                valid = (y >= 0) & (y < height) & (x >= 0) & (x < width)
                y, x = np.clip(y, 0, height - 1), np.clip(x, 0, width - 1)
                missing = valid & ((fill[y, x] > 0) | ~outside[y, x])
                if not missing.any():
                    break
                step[missing] += 1
            found.append(valid & ~missing)
            samples.append(source[y, x].astype(float))
            distances.append(step[:, None])
        # Never extrapolate a stripe past an unobserved end or into a cut neighbour.
        both = found[0] & found[1]
        clean[yy[both], xx[both]] = np.rint(
            (samples[0] * distances[1] + samples[1] * distances[0]) / sum(distances)
        )[both]
    return clean


def _shared_cloth(part, spec):
    """One clean backing and one owner per pixel for a connected set of decorations."""
    shared = spec["shared_cloth"]
    masks = np.stack([_cut_mask(part.shape[:2], c) for c in spec["cuts"]])
    # Expand the outside of the assembly only. At internal joins assign the original masks first.
    distances = np.stack([distance_transform_edt(m < 128) for m in masks])
    closest = np.argmin(distances, axis=0)
    distance = np.min(distances, axis=0)
    union = np.rint(255 * np.clip(shared["margin"] + 0.5 - distance, 0, 1)).astype(np.uint8)
    region = union > 0
    owners = {
        c["id"]: np.where(closest == i, union, 0).astype(np.uint8)
        for i, c in enumerate(spec["cuts"])
    }
    rgb = part[..., :3].copy()
    h, w = region.shape
    points = np.asarray(shared["seam"], dtype=float)
    center = np.interp(np.arange(h), points[:, 1], points[:, 0])
    offset = np.arange(w)[None, :] - center[:, None]
    width = shared["seam_half_width"]
    stripe = np.abs(offset) <= width + 2
    nearby = cv2.dilate(region.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    clean = cv2.inpaint(rgb, (region | (stripe & nearby)).astype(np.uint8), 4, cv2.INPAINT_TELEA)
    # Continue the curved lapel through the cord. Sample along the lapel rather than extending
    # its red colour sideways into the white blouse or into another movable knot.
    yy, xx = np.where(region & stripe)
    samples, steps = [], []
    for sign in (-1, 1):
        step = np.ones_like(yy)
        for _ in range(h):
            row = np.clip(yy + sign * step, 0, h - 1)
            col = np.clip(xx + center[row] - center[yy], 0, w - 1)
            lo, hi = np.floor(col).astype(int), np.ceil(col).astype(int)
            blocked = (region[row, lo] | region[row, hi]) & (step < h)
            if not blocked.any():
                break
            step[blocked] += 1
        frac = (col - lo)[:, None]
        samples.append(rgb[row, lo] * (1 - frac) + rgb[row, hi] * frac)
        steps.append(step[:, None])
    across = (samples[0] * steps[1] + samples[1] * steps[0]) / (steps[0] + steps[1])
    weight = np.clip((width + 2 - np.abs(offset[yy, xx])) / 2, 0, 1)[:, None]
    clean[yy, xx] = np.rint(clean[yy, xx] * (1 - weight) + across * weight)
    # A lapel and its cord can have the same red pigment. Keep the lapel on the
    # garment except where the registered foreground actually crosses its seam.
    crossings = np.zeros(region.shape, np.uint8)
    for crossing in shared["crossings"]:
        crossings = np.maximum(crossings, _cut_mask(region.shape, crossing))
    seam_coverage = crossings.astype(float) / 255
    clean[stripe] = np.rint(
        rgb[stripe] * (1 - seam_coverage[stripe, None])
        + clean[stripe] * seam_coverage[stripe, None]
    )
    # Bright, neutral cloth (including the negative spaces inside each loop) stays on the blouse.
    neutral = np.ptp(rgb.astype(float), axis=2) < 24
    cloth = neutral & (rgb.mean(axis=2) >= clean.mean(axis=2) - 2)
    clean[cloth] = rgb[cloth]
    ink = ~neutral & region & (~stripe | (crossings > 128))
    shadow = np.clip((4.5 - distance_transform_edt(~ink)) / 2, 0, 1)[..., None]
    clean = np.rint(rgb * (1 - shadow) + clean * shadow).astype(np.uint8)
    return clean, owners


def _lift(part, cut, backing=None, mask=None, *, blocked=None):
    if mask is None:
        mask = _cut_mask(part.shape[:2], cut)
    alpha = part[..., 3].astype(np.float32) / 255
    inside = (mask > 0) & (alpha > 0)
    if not inside.any():
        raise ValueError(f"局部选区没有角色像素：{cut['id']}")
    matte = (mask / 255).astype(np.float32)
    paint = part[..., :3].astype(np.float32)
    clean = (
        backing
        if backing is not None
        else _underpaint(part, mask, cut.get("cloth_slope"), blocked=blocked)
    )
    outside = (alpha > 0.25) & ~inside
    back = part.copy()
    if cut.get("silhouette"):
        distance = cv2.distanceTransform((~outside).astype("uint8"), cv2.DIST_L2, 5)
        inset, feather = 1.5, 4.0
        family = cut.get("group", "").split("/")[-1]
        if family in ("SwingRear", "SwingHair", "SwingPetal"):
            from .motion_plan import overlap_profile

            role = "pleat" if family == "SwingPetal" else "lock"
            inset = overlap_profile(inside, role)
            # Never let the donor jump across the transparent gap between
            # two adjacent tips. Grow only from a connected, painted edge.
            reach = outside.astype(np.uint8)
            for _ in range(int(inset.max() + feather)):
                reach = cv2.dilate(reach, np.ones((3, 3), np.uint8)) & (alpha > 0.25)
            distance[reach == 0] = np.inf
        if family == "SwingSleeve":
            # A sleeve edge tilts around the upper arm while the skin can
            # also twist with the forearm. Continue the backing across the
            # join, never outside the original silhouette. Avoid duplicating
            # an entire tassel or flounce on very narrow selections.
            _, _, w, h = cv2.boundingRect(inside.astype(np.uint8))
            inset = max(inset, min(0.39 * min(w, h), 0.18 * max(w, h)))
            feather = max(feather, 0.35 * inset)
        overlap = 1 - np.clip((distance - inset) / feather, 0, 1)
        remaining = alpha * (1 - matte * (1 - overlap))
        opacity = np.divide(alpha - remaining, 1 - remaining, out=matte.copy(), where=remaining < 1)
    else:
        # Remove the plate-coloured fringe from a badge or cord on opaque cloth.
        gap = np.max(np.abs(clean - paint), axis=2)
        opacity = alpha * matte * np.clip(gap / 12, 0, 1)
        if backing is not None:
            # Carry opaque coloured ink and translucent cast shadows, leaving surrounding
            # white cloth on the backing even where interpolation differs by a few levels.
            chroma = np.ptp(paint, axis=2)
            ink = np.clip((chroma - 23) / 38, 0, 1)
            ink *= np.clip(gap / 24, 0, 1)
            opacity = alpha * matte * ink

        if cut.get("solid"):
            interior = cv2.distanceTransform((mask > 128).astype("uint8"), cv2.DIST_L2, 5)
            opacity = np.maximum(opacity, alpha * matte * np.clip(interior - 1, 0, 1))
        remaining = np.divide(alpha - opacity, 1 - opacity, out=alpha.copy(), where=opacity < 1)
    back_rgb = paint + (clean - paint) * matte[..., None]
    back_rgb = np.where(
        ((mask > 0) if backing is not None else (opacity > 0))[..., None], back_rgb, paint
    )
    back[..., :3] = np.rint(back_rgb)
    # A translucent edge over a new backing may require a negative or >255 foreground
    # colour. Raise its opacity just enough to keep the inverse composite in gamut.
    backing = back[..., :3].astype(np.float32)
    diff = paint - backing
    room = np.where(diff >= 0, 255 - backing, backing)
    required = alpha * np.max(np.abs(diff) / np.maximum(room, 1), axis=2)
    opacity = np.minimum(alpha, np.ceil(255 * np.maximum(opacity, required)) / 255)
    remaining = np.divide(alpha - opacity, 1 - opacity, out=remaining, where=opacity < 1)
    back[..., 3] = np.rint(255 * remaining)
    under = (back[..., 3].astype(np.float32) / 255) * (1 - opacity)
    color = ((opacity + under)[..., None] * paint - under[..., None] * backing) / np.maximum(
        opacity[..., None], 1e-6
    )
    front = np.empty_like(part)
    front[..., :3] = np.rint(np.clip(color, 0, 255))
    front[..., 3] = np.rint(255 * opacity)
    return back, front


def decoration_footprints(specs):
    """Native footprints of registered accessories that can expose other moving layers."""
    guards = {}
    for parent, spec in specs.items():
        shape = tuple(reversed(spec["size"]))
        masks = [
            _cut_mask(shape, cut)
            for cut in spec["cuts"]
            if cut["group"] in {"SwingRibbon", "PinnedAccessory", "SewnDetail", "DrapedCord"}
        ]
        if masks:
            guards[parent] = np.maximum.reduce(masks)
    return guards


def apply_registered_cuts(
    layers, folder, original, recipe=None, *, measured_parents=None, protected_paint=None
):
    """Apply native masks, retain the hidden backing and verify neutral reconstruction."""
    specs = recipe or {}
    reports = dict(measured_parents or {})
    if not specs and not reports:
        return
    parents = {layer.get("id") for layer in layers}
    existing = set(parents)
    for parent_id, spec in specs.items():
        if parent_id not in parents:
            raise ValueError(f"细拆选区的父层不存在：{parent_id}")
        for cut in spec["cuts"]:
            name = cut["id"]
            if name in existing or not name.isascii() or not name.replace("_", "").isalnum():
                raise ValueError(f"细拆图层 ID 须唯一且由英文、数字或下划线组成：{name}")
            existing.add(name)
    for parent in list(layers):
        spec = specs.get(parent.get("id"))
        if not spec:
            continue
        file = folder / parent["image"]["path"]
        with Image.open(file) as im:
            if list(im.size) != spec["size"]:
                raise ValueError(f"细拆选区与父层尺寸不符：{parent['name']}")
            base = np.array(im.convert("RGBA"))
        original_plate = Image.fromarray(base)
        behind, above = [], []
        measurements = {}
        coverage = Image.new("L", original_plate.size)
        rect = parent["rect"]
        sx, sy = rect["width"] / base.shape[1], rect["height"] / base.shape[0]
        cloth_back, masks = _shared_cloth(base, spec) if "shared_cloth" in spec else (None, {})
        substrates = {}
        blocked = np.zeros(base.shape[:2], bool)
        for cut in spec["cuts"]:
            if "cheek_edge" in cut:
                continue
            if cut["id"] not in masks:
                masks[cut["id"]] = _cut_mask(base.shape[:2], cut)
            blocked |= (masks[cut["id"]] > 0) & (base[..., 3] > 0)
        valid = (base[..., 3] > 64) & ~blocked
        depth = cv2.distanceTransform(np.uint8(~valid), cv2.DIST_L2, 5)
        for cut in spec["cuts"]:
            before = Image.fromarray(base)
            is_ear = "cheek_edge" in cut
            base, pixels = (
                _split_ear(base, cut)
                if is_ear
                else _lift(base, cut, cloth_back, masks[cut["id"]], blocked=blocked)
            )
            image = Image.fromarray(pixels)
            name = cut["id"]
            backing = Image.fromarray(base)
            together = (
                Image.alpha_composite(image, backing)
                if is_ear
                else Image.alpha_composite(backing, image)
            )
            alpha = image.getchannel("A")
            if not is_ear:
                hidden = (np.asarray(alpha) > 128) & (base[..., 3] > 128)
                # Measure only supported overlap. A free end with air behind
                # it does not require a second silhouette on the parent.
                reach = float(depth[hidden].max(initial=0))
                substrates[name] = {
                    "overlap_px": int(hidden.sum()),
                    "max_donor_distance_px": round(reach, 2),
                    "method": "registered_seam" if cloth_back is not None else "local",
                    "inspect_uncovered": cloth_back is None
                    and reach > max(5, min(base.shape[:2]) * 0.025),
                }
            coverage = ImageChops.lighter(coverage, alpha)
            measurements[name] = compare_paint(before, together, alpha)
            bounds = image.getbbox()
            if not bounds:
                raise ValueError(f"选区未分离出可见图层：{name}")
            l, t, r, b = bounds
            path = "parts/" + name + ".png"
            cropped = image.crop((l, t, r, b))
            cropped.save(folder / path)
            tags = list(cut.get("tags", parent["tags"]))
            if name.endswith(("_l", "_r")):
                side = "left" if name.endswith("_l") else "right"
                tags = [k for k in tags if k not in ("left", "right")] + [side]
            entry = {
                "id": name,
                "name": name,
                "tags": tags,
                "group": parent["group"] + "/" + cut["group"],
                "image": {"path": path, "width": r - l, "height": b - t},
                "rect": {
                    "left": rect["left"] + sx * l,
                    "top": rect["top"] + sy * t,
                    "width": sx * (r - l),
                    "height": sy * (b - t),
                },
            }
            (behind if is_ear else above).append((entry, cropped, (l, t)))
        plate = Image.fromarray(base)
        stack = [*behind, (parent, plate, (0, 0)), *reversed(above)]
        rebuilt = Image.new("RGBA", original_plate.size)
        for _, artwork, xy in stack:
            rebuilt.alpha_composite(artwork, xy)
        result = compare_paint(original_plate, rebuilt, coverage)
        for name, score in [(parent["name"], result), *measurements.items()]:
            if score["max_rgb_error"] > 2 or score["max_alpha_error"] > 2:
                raise ValueError(f"细拆重组误差超过 2/255：{name} {score}")
        reports[parent["id"]] = {"combined": result, "cuts": measurements, "backings": substrates}
        plate.save(file)
        i = layers.index(parent)
        layers[i : i + 1] = [entry for entry, _, _ in stack]
    (folder / "split-fidelity.json").write_text(
        json.dumps(
            {
                "method": "Native parent pixels, source-over on black and white; worst RGB channel and separate alpha",
                "max_level_error_allowed": 2,
                "parents": reports,
                "protected_underpaint": protected_paint or {},
            },
            ensure_ascii=False,
            indent=2,
        )
    )
