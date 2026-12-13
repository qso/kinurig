"""Paint-aware anatomy, topology spacing and weight guides shared by standing models."""

from __future__ import annotations

import hashlib
import json

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist

from .flow_mesh import apply, topology


def articulation(layers, folder):
    if folder is None or not (folder / "motion-surfaces.json").is_file():
        return {}
    plan = json.loads((folder / "motion-surfaces.json").read_bytes()).get("articulation", {})
    table = {r["id"]: r for r in layers if r.get("id")}
    for k, receipt in plan.get("receipts", {}).items():
        if k not in table or table[k]["rect"] != receipt["rect"]:
            raise ValueError(f"关节原画范围变化，请重新定位 {k}")
        with Image.open(folder / table[k]["image"]["path"]) as im:
            if hashlib.sha256(im.convert("RGBA").tobytes()).hexdigest() != receipt["rgba_sha256"]:
                raise ValueError(f"关节绘面已变化，请重新定位 {k}")
    return plan


def compiler_arm_names(layers, plan):
    """Preserve the common parent of a segmented limb during rig generation.

    A bilateral name suffix can create an extra symmetry cage on just
    the upper drawing. Use descriptive internal names on the compiler copy.
    Immutable layout IDs, side tags and the artist's files stay unchanged.
    """
    arms = plan.get("arms", {})
    tips = {key: i for arm in arms.values() for i, key in enumerate(arm["layers"])}
    changed = {}
    for layer in layers:
        k = layer["id"]
        if k in tips:
            suffix = ("上臂", "前臂", "手掌")[tips[k]]
        elif set(arms).intersection(layer.get("tags", [])) and "ShoulderSilk" in (
            layer.get("group") or ""
        ).split("/"):
            suffix = "随上臂"
        else:
            continue
        layer["name"] = f"{layer['name']} · {suffix}"
        changed[k] = layer["name"]
    return changed


def joint_support(arm, segment):
    """Use the same canvas-space cross sections on either side of an overlap."""
    path = np.asarray(arm["path_px"], dtype=float)
    result = []
    for i in (segment, segment + 1):
        if i not in (1, 2):
            continue
        center = np.array(arm["anchors_px"][i])
        radius = arm["joint_widths_px"][i - 1] * 0.5
        reach = arm["blend_px"][i - 1] * 0.57
        k = np.argmin(np.linalg.norm(path - center, axis=1))
        axis = path[min(k + 1, len(path) - 1)] - path[max(0, k - 1)]
        if np.linalg.norm(axis) < 1e-6:
            raise ValueError("关节处缺少连续的肢体中线")
        axis /= np.linalg.norm(axis)
        normal = axis[::-1] * [-1, 1]
        for along in (-reach, 0.0, reach):
            for across in (-0.79, 0.0, 0.79):
                result.append((center + axis * along + across * radius * normal).tolist())
    return result


def _overlap_rows(arm, joint, rows, folder):
    """Fit a common strip to opaque paint, including asymmetric seam allowance.

    The foreground fades across the cut. The lower drawing may extend beyond
    that fade, so the highest-coverage part need not straddle the nominal FK
    pivot. Work on a common canvas grid even when the two source DPIs differ.
    """
    center = np.array(arm["anchors_px"][joint])
    width = arm["joint_widths_px"][joint - 1]
    blend = arm["blend_px"][joint - 1]
    path = np.asarray(arm["path_px"], dtype=float)
    n = np.argmin(np.linalg.norm(path - center, axis=1))
    tangent = path[min(n + 1, len(path) - 1)] - path[max(n - 1, 0)]
    if min(width, blend, np.linalg.norm(tangent)) <= 1e-6:
        return []
    tangent /= np.linalg.norm(tangent)
    axes = np.column_stack((tangent, tangent[::-1] * [-1, 1]))
    # Bound the work independently of the original sheet resolution.
    h, w = np.clip(np.ceil([2 * blend, 1.5 * width]).astype(int), 16, 256)
    x, y = np.meshgrid(np.linspace(-blend, blend, h), np.linspace(-0.75 * width, 0.75 * width, w))
    local = np.column_stack((x.ravel(), y.ravel()))
    canvas = center + local @ axes.T
    keep = np.ones(len(canvas), bool)
    for layer_id in arm["layers"][joint - 1 : joint + 1]:
        row = rows[layer_id]
        r = row["rect"]
        uv = (canvas - [r["left"], r["top"]]) / [r["width"], r["height"]]
        with Image.open(folder / row["image"]["path"]) as image:
            alpha = np.asarray(image.convert("RGBA").getchannel("A"))
        ij = np.floor(uv * alpha.shape[::-1]).astype(int)
        keep &= ((uv >= 0) & (uv < 1)).all(axis=1)
        indices = np.flatnonzero(keep)
        keep[indices] &= alpha[ij[indices, 1], ij[indices, 0]] >= 128
    shared = local[keep]
    if len(shared) < 9 or np.ptp(shared[:, 1]) < 0.45 * width:
        return []
    # Estimate a separate leading and trailing edge at each station. This
    # preserves the direction of a diagonal wrist instead of flattening it.
    low, high = np.quantile(shared[:, 1], [0.055, 0.945])
    points = []
    for u in np.linspace(low, high, 4):
        section = shared[np.abs(shared[:, 1] - u) < 0.105 * width, 0]
        if len(section) < 2:
            continue
        a, b = np.quantile(section, [0.04, 0.96])
        for t in (a, b):
            points.append((center + axes @ [t, u]).tolist())
    return points


def _align_joints(plan, table, rows, folder):
    for arm in plan.get("arms", {}).values():
        points = [_overlap_rows(arm, i, rows, folder) for i in (1, 2)]
        if min(map(len, points)) < 6:
            continue
        for i, key in enumerate(arm["layers"]):
            reg = table[key]
            reg["joint_support_px"] = [p for band in points[max(0, i - 1) : i + 1] for p in band]
            reg["joint_source"] = "shared_paint"


def _paired_support(plan, table, meshes, rest):
    """Give both plates the same short strip of triangles over a painted cut.

    Copy existing marginal knots as well as the two rows of new ones. If
    just the inner knots match, the triangulator's two diagonals can still
    take opposite routes across an elbow. The strip can extend through the
    *transparent* allowance without editing alpha, UVs or the painter's PSD.
    """
    additions = {}
    for arm in plan.get("arms", {}).values():
        layers = arm["layers"]
        if not table[layers[0]].get("joint_source"):
            continue
        ids = [meshes[k]["target"].removeprefix("mesh:") for k in layers]
        if not all(m in rest and len(rest[m]) >= 3 for m in ids):
            continue
        # The two outer segments carry just one band each. The forearm
        # receives their union without linking the elbow to the wrist.
        for i, end in enumerate((layers[0], layers[-1])):
            band = np.asarray(table[end]["joint_support_px"])
            width = arm["joint_widths_px"][i]
            tolerance = min(1.45, 0.06 * width)
            pair = ids[i : i + 2]
            existing = np.vstack([rest[m] for m in pair])
            nearby = existing[cdist(existing, band).min(1) < 0.23 * width]
            for mesh in pair:
                current = rest[mesh]
                copy = nearby[cdist(nearby, current).min(1) > tolerance]
                anchors = band[cdist(band, current).min(1) > tolerance]
                if len(nearby):
                    anchors = anchors[cdist(anchors, nearby).min(1) > max(1.75, width * 0.07)]
                additions.setdefault(mesh, []).extend(np.vstack((copy, anchors)).tolist())
    return additions


def _strip_points(pos, v, samples):
    """Allow extrapolation past a cut only in a verified affine rest frame."""
    material = np.column_stack((pos, np.ones(len(pos))))
    matrix, _, rank, _ = np.linalg.lstsq(material, v, rcond=None)
    difference = (material @ matrix - v) * np.ptp(pos, axis=0) / np.ptp(v, axis=0)
    if rank != 3 or np.linalg.norm(difference, axis=1).max() > 0.8:
        return None
    return np.column_stack((samples, np.ones(len(samples)))) @ matrix


def regions(layers, plan):
    rows = {r["id"]: r for r in layers if r.get("id") and not r.get("variant")}
    table = {}
    for side, arm in plan.get("arms", {}).items():
        for i, (k, kind) in enumerate(
            zip(arm["layers"], ("upper_arm", "forearm", "hand"), strict=True)
        ):
            table[k] = {
                "kind": kind,
                "side": side,
                "axis": arm["anchors_px"][i : i + 2],
                "joint_support_px": joint_support(arm, i),
            }
    for side, leg in plan.get("legs", {}).items():
        table[leg["layer"]] = {"kind": "leg", "side": side}
    if chest := plan.get("bust"):
        table[chest["layer"]] = {"kind": "bodice"}
        table[chest["waist"]] = {"kind": "waist"}
        table[chest["yoke"]] = {"kind": "yoke"}
        for att in chest["attachments"]:
            table[att] = {"kind": "clasp" if "accessory" in rows[att]["tags"] else "overlay"}
    from .cuff import assembly

    for k, mount in assembly(layers).items():
        if mount["side"] in plan.get("arms", {}):
            table[k] = {
                "kind": "clasp" if k == mount["pin"] else "cuff",
                "pivot_px": mount["pivot_px"],
            }
    for k, r in rows.items():
        tags = set(r.get("tags", ()))
        if "foot" in tags and tags & {"left", "right"}:
            table[k] = {"kind": "foot"}
        elif "leg" in tags and k not in table and not tags & {"accessory", "rigid"}:
            # An unreviewed single leg may receive a middle row, but not a new cut.
            rect = r["rect"]
            if rect["height"] > 3 * rect["width"]:
                table[k] = {"kind": "leg"}
        elif "arm" in tags and k not in table and not tags & {"accessory", "rigid"}:
            table[k] = {"kind": "arm"}
        elif (
            plan
            and "bottom" in tags
            and "ribbon" not in tags
            and min(r["rect"]["width"], r["rect"]["height"]) > 55
        ):
            if "skirt" in tags:
                table[k] = {"kind": "train"}
            elif (r.get("group") or "").endswith("/SwingPetal"):
                table[k] = {"kind": "pleat"}
    return table


def outline_policy(region, rect):
    """Angular details earn closer sampling than long straight stretches."""
    kind = region["kind"]
    density = {
        "upper_arm": 9,
        "forearm": 10,
        "arm": 18,
        "hand": 8.5,
        "leg": 20,
        "foot": 8.8,
        "bodice": 11,
        "cuff": 7,
        "clasp": 5,
        "overlay": 10,
        "waist": 10,
        "yoke": 10,
    }
    if kind in ("train", "pleat"):
        length = max(rect["width"], rect["height"])
        step = float(np.clip(length / (5.6 if kind == "train" else 7.1), 12.0, 125.0))
        margin = min(step * 0.134, min(rect["width"], rect["height"]) * 0.082)
        # A short broad fold can turn inside out on a single near-collinear
        # ear of the outline. Allow a little more clearance around its corners.
        if kind == "pleat" and min(rect["width"], rect["height"]) > 0.70 * length:
            margin *= 1.34
        return {
            "outerMargin": round(margin, 2),
            "wrap": round(margin * 2.6, 2),
            "interiorDensity": 34,
            "maxEdgeDistance": round(step, 2),
            "edgeMode": "SINGLE",
        }
    length = max(rect["width"], rect["height"])
    step = float(np.clip(length / density[kind], 6.0, 59.0))
    margin = min(step * 0.17, min(rect["width"], rect["height"]) * 0.048)
    wrap = 1.55 * margin
    if kind == "hand":
        # Retain independent finger contours. Larger clearance lets a single
        # edge span a smooth wrist instead of following antialiased pixels.
        step *= 1.6
        wrap, margin = 1.872 * margin, margin * 1.35
    elif kind in ("bodice", "cuff", "clasp", "overlay", "waist", "yoke"):
        step *= 1.25
        wrap, margin = 1.55 * 1.6 * margin, margin * 1.2
    return {
        "outerMargin": round(margin, 2),
        "wrap": round(wrap, 2),
        "interiorDensity": 26,
        "maxEdgeDistance": round(step, 2),
        "edgeMode": "SINGLE",
    }


def _rings(v, tri, reg):
    """Intersect normal sections with the actual triangles, not their bounding box."""
    kind = reg["kind"]
    axis = np.array(reg.get("axis", [[0, 0], [0, 1]]), float)
    tangent = axis[1] - axis[0]
    tangent /= max(np.linalg.norm(tangent), 1.0e-8)
    if kind == "hand":
        tangent = np.array([0.0, 1.0])
    basis = np.column_stack(([tangent[1], -tangent[0]], tangent))
    local = v @ basis
    spans = local[tri]
    begin, end = local[:, 1].min(), local[:, 1].max()
    height = end - begin
    count = {
        "leg": 28,
        "foot": 8,
        "hand": 13,
        "forearm": 11,
        "upper_arm": 11,
        "arm": 19,
        "bodice": 8,
        "cuff": 5,
        "clasp": 4,
        "overlay": 8,
        "waist": 8,
        "yoke": 7,
        "train": 10,
        "pleat": 10,
    }[kind]
    steps = np.linspace(0.053, 0.947, count)
    if kind == "leg":
        bend = reg.get("knee_depth", 0.54)
        steps = np.sort(
            np.r_[steps[np.abs(steps - bend) > 0.11], bend + np.linspace(-0.105, 0.105, 9)]
        )
    anchors = []
    a = spans.reshape(-1, 2)
    b = np.roll(spans, -1, 1).reshape(-1, 2)
    spacing = height / count
    for i, f in enumerate(steps):
        y = begin + height * f
        hits = (a[:, 1] <= y) != (b[:, 1] <= y)
        p, q = a[hits], b[hits]
        if not len(p):
            continue
        intercept = p[:, 0] + (y - p[:, 1]) * (q[:, 0] - p[:, 0]) / (q[:, 1] - p[:, 1])
        intervals = np.sort(intercept.reshape(-1, 2), axis=1)
        sections = []
        for l, r in sorted(intervals.tolist()):
            if not sections or l > sections[-1][1] + 0.02:
                sections.append([l, r])
            else:
                sections[-1][1] = max(sections[-1][1], r)
        for left, right in sections:
            width = right - left
            if width < max(3, 0.42 * spacing):
                continue
            near_bend = kind == "leg" and abs(f - reg.get("knee_depth", 0.54)) < 0.14
            if kind in ("train", "pleat"):
                n = int(np.clip(round(width / spacing * 1.16), 1, 13))
                fractions = (np.arange(n) + 0.5 + 0.14 * ((i % 2) * 2 - 1)) / n
            elif kind == "bodice":
                fractions = np.array([0.075, 0.17, 0.28, 0.39, 0.49, 0.6, 0.71, 0.83, 0.925])
            elif kind in ("upper_arm", "forearm", "leg", "foot", "arm"):
                fractions = (
                    [0.23, 0.5, 0.77]
                    if near_bend or (f < 0.28 or f > 0.72) or i % 2 == 0
                    else [0.33, 0.67]
                )
            else:
                n = int(np.clip(round(width / spacing) - 1, 1, 7))
                fractions = np.arange(1, n + 1) / (n + 1)
            for frac in fractions:
                # The upper and lower edges of a fitted panel have a
                # scallop rather than a constant slope across both lobes.
                rise = 0.0
                if kind == "bodice":
                    rise = -0.042 * height * np.cos(4 * np.pi * frac) * np.sin(np.pi * f)
                p0 = np.array([left + frac * width, y + rise]) @ basis.T
                anchors.append(p0)
    anchors = np.asarray(anchors).reshape(-1, 2)
    if reg.get("joint_support_px"):
        shared = np.asarray(reg["joint_support_px"])
        anchors = anchors[cdist(anchors, shared).min(1) > 0.47 * spacing]
        return np.vstack((shared, anchors)), spacing * 0.81
    return anchors, spacing


def _additions(v, tri, edges, candidates, spacing):
    """Keep a clearance around the perimeter and omit near-duplicate knots."""
    if not len(candidates):
        return []
    from scipy.spatial import cKDTree

    outline = v[edges]
    a, b = outline[:, 0], outline[:, 1]
    d = b - a
    length2 = (d * d).sum(1)
    p = candidates[:, None, :] - a
    f = np.clip((p * d).sum(2) / np.maximum(length2, 1.0e-8), 0, 1)
    clearance = np.linalg.norm(p - f[..., None] * d, axis=2).min(1)
    nearby = cKDTree(v).query(candidates)[0]
    faces = v[tri]
    root = faces[:, 0]
    ab, ac = faces[:, 1] - root, faces[:, 2] - root

    def cross(u, w):
        return u[..., 0] * w[..., 1] - u[..., 1] * w[..., 0]

    areas = cross(ab, ac)
    z = candidates[:, None, :] - root
    denom = np.where(abs(areas) > 1e-6, areas, np.nan)
    u, w = cross(z, ac) / denom, cross(ab, z) / denom
    solid = np.any((u > -0.0001) & (w > -0.0001) & (u + w < 1.0001), axis=1)
    keep = solid & (clearance >= max(1.4, spacing * 0.245)) & (nearby > max(1.9, 0.34 * spacing))
    valid = candidates[keep]
    if not len(valid):
        return []
    answer = []
    distance = cdist(valid, valid)
    for i, _ in enumerate(valid):
        if not answer or np.min(distance[i, answer]) > 0.33 * spacing:
            answer.append(i)
    return valid[answer]


def knee_center(layer, folder):
    """The popliteal narrowing separates the thigh and calf on a standing leg."""
    rect = layer["rect"]
    if rect["height"] < 2.4 * rect["width"]:
        return None
    with Image.open(folder / layer["image"]["path"]) as im:
        mask = np.asarray(im.convert("RGBA").getchannel("A")) > 112
    if mask.shape[0] < 60:
        return None
    width = gaussian_filter1d(mask.sum(1).astype(float), max(1.0, len(mask) * 0.016))
    t = np.linspace(0.0, 1.0, len(width))
    rows = np.flatnonzero((t > 0.39) & (t < 0.67))
    k = int(rows[np.argmin(width[rows])])
    if (
        k in (rows[0], rows[-1])
        or width[k] < 6
        or max(width[k : round(0.81 * len(t))]) < 1.06 * width[k]
    ):
        return None
    # The visible kneecap centre is just above the thinnest section.
    k = max(0, k - round(0.39 * width[k]))
    x = np.flatnonzero(mask[k])
    if len(x) < 4:
        return None
    return [
        round(rect["left"] + (x.mean() + 0.5) * rect["width"] / mask.shape[1], 3),
        round(rect["top"] + (k + 0.5) * rect["height"] / len(t), 3),
    ]


def _local_points(pos, v, tri, candidates, key):
    """Invert each triangle separately. A resting cage can already be curved."""

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    def basis(p):
        start, end, side = p[tri].transpose(1, 0, 2)
        return start, end - start, side - start

    start, ab, ac = basis(pos)
    origin, ub, uc = basis(v)
    area = cross(ab, ac)
    signed = area * cross(ub, uc)
    # Vertex indices are shared by these two exports. An unordered map would
    # orient different triangles inconsistently, including large interior ones.
    if min(abs(area[signed > 0]).sum(), abs(area[signed < 0]).sum()) > 0.005 * abs(area).sum():
        raise ValueError(f"{key} 顶点顺序或变形器空间发生变化")
    offset = candidates[:, None, :] - start
    denom = np.where(abs(area) > 1e-6, area, np.nan)
    a, b = cross(offset, ac) / denom, cross(ab, offset) / denom
    clearance = np.minimum(np.minimum(a, b), 1 - a - b)
    pick = np.nanargmax(clearance, axis=1)
    i = np.arange(len(candidates))
    if clearance[i, pick].min() < -0.0002:
        raise ValueError(f"{key} 支撑点落在轮廓之外")
    return origin[pick] + a[i, pick, None] * ub[pick] + b[i, pick, None] * uc[pick]


async def add_anatomy_points(session, layers, plan, meshes, rest, folder):
    table = regions(layers, plan)
    report = {}
    changes = []
    originals = {r["id"]: r for r in layers}
    _align_joints(plan, table, originals, folder)
    paired = _paired_support(plan, table, meshes, rest)
    for key, reg in table.items():
        mesh = meshes[key]["target"][5:]
        if mesh not in rest:
            continue
        pos = rest[mesh]
        v, tri, edges = await topology(session, mesh)
        if len(v) != len(pos) or len(tri) == 0 or np.ptp(v, axis=0).min() < 1.0e-6:
            raise ValueError(f"骨骼网格 {key} 无法复现中立状态")
        if reg["kind"] == "leg" and (pt := knee_center(originals[key], folder)):
            reg["knee_px"] = pt
            reg["knee_depth"] = float(
                np.clip((pt[1] - pos[:, 1].min()) / np.ptp(pos[:, 1]), 0.27, 0.73)
            )
        samples, spacing = _rings(pos, tri, reg)
        points = None
        if extra := paired.get(mesh):
            regular = samples[len(reg["joint_support_px"]) :]
            keep = _additions(pos, tri, edges, regular, spacing)
            if len(keep):
                keep = keep[cdist(keep, extra).min(1) > min(3.3, 0.51 * spacing)]
            candidates = np.vstack((extra, np.asarray(keep).reshape(-1, 2)))
            points = _strip_points(pos, v, candidates)
            if points is not None:
                reg["matched_anchors"] = len(extra)
        if points is None:
            candidates = _additions(pos, tri, edges, samples, spacing)
        report[mesh] = dict(
            reg, layer=key, added=len(candidates), rest_box=[*pos.min(0), *pos.max(0)]
        )
        if not len(candidates):
            continue
        # Vectors in a warp's local coordinates can differ by orders of
        # magnitude across pieces. Recover that map from the native export.
        if points is None:
            points = _local_points(pos, v, tri, candidates, key)
        for first in range(0, len(points), 96):
            changes.append(
                {
                    "operation": "canvas_topology",
                    "request": {
                        "id": mesh,
                        "action": "add_points",
                        "anchors": [
                            {"x": float(x), "y": float(y)} for x, y in points[first : first + 96]
                        ],
                    },
                }
            )
        changes.append(
            {"operation": "canvas_topology", "request": {"id": mesh, "action": "retriangulate"}}
        )
    for index in range(0, len(changes), 24):
        await apply(session, changes[index : index + 24], "沿关节、肌腹与衣片弧线布点")
    for mesh, row in report.items():
        v, t, e = await topology(session, mesh)
        row.update(
            boundary=len(np.unique(e)),
            interior=len(np.unique(t)) - len(np.unique(e)),
            triangles=len(t),
        )
    return report
