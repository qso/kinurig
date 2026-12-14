"""Thin nearly straight edges of hanging fabric without moving painted contours."""

import cv2
import numpy as np
from PIL import Image

from .flow_mesh import apply, topology


def crosses(ring, a, b):
    """A shortcut across a fork or notch must not cross another edge."""
    x, y = ring, np.roll(ring, -1, axis=0)

    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    ab = cross(b - a, x - a) * cross(b - a, y - a)
    xy = cross(y - x, a - x) * cross(y - x, b - x)
    return np.any((ab < -1e-7) & (xy < -1e-7))


def simplify(v, e, mask, thickness, spacing):
    """Remove only redundant samples on a single simple outer loop.

    Holes and disconnected lobes are kept. A shortcut must span less than
    the local support budget AND cover the previously supported ink.
    """
    neighbors = {}
    for a, b in e:
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
    if not all(len(p) == 2 for p in neighbors.values()):
        return []
    if len(neighbors) < 9:
        return []
    cycle = [next(iter(neighbors))]
    while len(cycle) < len(neighbors):
        onward = [i for i in neighbors[cycle[-1]] if i not in cycle]
        if not onward:
            return []
        cycle.append(onward[0])
    if cycle[-1] not in neighbors[cycle[0]]:
        return []
    # Never clip a painted pixel. The guard band also protects texture filtering.
    mask = cv2.dilate(np.uint8(mask >= 24), np.ones((3, 3), np.uint8))

    def present(ids):
        out = np.zeros(mask.shape, np.uint8)
        cv2.fillPoly(out, [np.rint((v[ids] - 0.5) * 16).astype(np.int32)], 1, shift=4)
        return out

    mask &= present(cycle)
    answer = []
    while len(cycle) > 8:
        candidates = []
        for j, k in enumerate(cycle):
            a, b, c = v[[cycle[j - 1], k, cycle[(j + 1) % len(cycle)]]]
            span = np.linalg.norm(a - c)
            if span > max(spacing * 1.16, thickness * 1.84) or span < 0.1:
                continue
            short = min(np.linalg.norm(a - b), np.linalg.norm(b - c))
            dist = np.linalg.norm(
                b - a - np.clip((b - a) @ (c - a) / (span * span), 0, 1) * (c - a)
            )
            if (
                dist > min(0.29 * thickness, 0.45 * span)
                or short > thickness * 0.8
                and dist > thickness * 0.084
            ):
                continue
            ids = cycle[:j] + cycle[j + 1 :]
            if crosses(v[ids], v[cycle[j - 1]], v[cycle[(j + 1) % len(cycle)]]):
                continue
            if np.any(mask & (1 - present(ids))):
                continue
            candidates.append((dist + 0.42 * short, j))
        if not candidates:
            break
        _, j = min(candidates)
        answer.append(int(cycle.pop(j)))
    return answer


async def compact_boundaries(session, meshes, layers, guides, folder, rest):
    """Work in image coordinates. Never measure distances in warp-local UVs."""
    for key, g in guides.items():
        mesh = meshes[key]["target"].removeprefix("mesh:")
        verts, tris, edges = await topology(session, mesh)
        if mesh not in rest or len(verts) != len(rest[mesh]):
            raise ValueError(f"{key} 轮廓与中性位不匹配")
        row = layers[key]
        r = row["rect"]
        with Image.open(folder / row["image"]["path"]) as im:
            alpha = np.asarray(im.convert("RGBA"))[:, :, 3]
            scale = np.array(im.size) / [r["width"], r["height"]]
        coords = (rest[mesh] - [r["left"], r["top"]]) * scale
        if g.get("role") == "ribbon" or "outline_px" in g:
            thickness, spacing = g["width_px"] * scale[0], g["outline_px"] * scale[1]
        else:
            # Broad panels need a few more arc stations than tapered ones.
            density = {"mantle": 16, "train": 13, "pleat": 10, "lock": 10.5, "curl": 9}
            spacing = max(9, max(alpha.shape) / density[g["role"]])
            thickness = spacing * 0.72
        drop = simplify(coords, edges, alpha, thickness, spacing)
        # Delete as one transaction. The polygon check applies to the whole
        # result, never an arbitrary subset if the compiler rejects a vertex.
        before = len(np.unique(edges))
        g["boundary_before"] = before
        g["boundary_removed"] = 0
        if not drop:
            continue
        state = (await session.call("workspace_inspect", {"scope": "project"}))[0]
        before_node = state["history_node_id"]
        current = sorted(drop, reverse=True)
        ink = coverage(coords, tris, alpha.shape) & (alpha >= 8)
        for attempt in range(4):
            if not current:
                break
            edits = [
                dict(
                    operation="canvas_topology",
                    request=dict(id=mesh, action="delete", vertices=[idx]),
                )
                for idx in current
            ]
            edits.append(
                dict(operation="canvas_topology", request=dict(id=mesh, action="retriangulate"))
            )
            try:
                await apply(session, edits, "按轮廓曲率与原画覆盖控制边缘点")
            except RuntimeError as exc:
                if "topology_refused" not in str(exc):
                    raise
                g["retained"] = "topology"
                break
            v, tri, e = await topology(session, mesh)
            local = (v - [r["left"], r["top"]]) * scale
            lost = ink & ~coverage(local, tri, alpha.shape)
            loose = np.setdiff1d(np.arange(len(v)), tri)
            complete = len(v) == len(verts) - len(current) and len(np.unique(e)) == before - len(
                current
            )
            if complete and not lost.any() and not len(loose):
                g["boundary_removed"] = len(current)
                break
            # A native retriangulation may silently abandon an adjacent
            # lobe. Return to the exact source, protect the failed patch
            # and retry the safe part of the proposed reduction.
            await session.write("history", dict(node_id=before_node), op="checkout")
            restored = await topology(session, mesh)
            if not all(
                np.array_equal(a, b) for a, b in zip(restored, (verts, tris, edges), strict=True)
            ):
                raise ValueError(f"{key} 网格还原失败")
            failed = np.vstack([local[loose], np.argwhere(lost)[:, ::-1] + 0.5])
            if not len(failed):
                current = current[::2]
            else:
                from scipy.spatial import cKDTree

                distances = cKDTree(failed).query(coords[current])[0]
                keep = max(distances.min() + 0.01, spacing * (0.84 + attempt * 0.28))
                current = [i for i, d in zip(current, distances, strict=True) if d > keep]
            g["protected_patches"] = attempt + 1


def coverage(points, triangles, shape):
    out = np.zeros(shape, np.uint8)
    for face in np.rint((points[triangles] - 0.5) * 16).astype(np.int32):
        cv2.fillConvexPoly(out, face, 1, shift=4)
    return out.astype(bool)


def _detail_settings(row, material, region):
    """A small rigid pin needs a cage around its tips, not a trace of each ray."""
    tags = set(row.get("tags", ()))
    rect = row.get("rect")
    if not rect or row.get("reference"):
        return
    span = max(rect["width"], rect["height"])
    if span < 8:
        return
    if region.get("kind") == "clasp" or (
        material == "rigid" and not region and tags & {"headwear", "accessory"}
    ):
        # Larger thin ornaments (e.g. a halo) need more stations around
        # their long arcs. Do not reuse this rule for the fabric at a pin.
        density, margin, wrap, fill = (3.5, 0.17, 0.48, 24) if span < 80 else (6.5, 0.075, 0.16, 27)
        role = "hardware"
    elif {"face", "blush"} <= tags:
        # Many separate alpha islands can belong to a single soft gradient.
        density, margin, wrap, fill = 3.5, 0.17, 0.48, 24
        role = "wash"
    elif material == "fringe" and {"hair", "front"} <= tags and not row.get("variant"):
        density, margin, wrap, fill = 6.5, 0.09, 0.23, 32
        role = "fringe"
    elif (
        not region
        and not row.get("variant")
        and (
            (material == "fabric" and "ribbon" in tags) or (material == "rigid" and "rigid" in tags)
        )
    ):
        # Loose cloth without a registered three-section guide and rigid
        # trim drawn as a garment can otherwise inherit a pixel trace.
        density, margin, wrap, fill = 6.5, 0.09, 0.23, 32
        role = "trim" if material == "rigid" else "drape"
    else:
        return
    return role, {
        "maxEdgeDistance": round(float(np.clip(span / density, 6, 120)), 2),
        "outerMargin": round(min(span * margin, 27), 2),
        "wrap": round(min(span * wrap, 64), 2),
        "interiorDensity": fill,
        "edgeMode": "SINGLE",
    }


async def _compact_detail(session, key, mesh, row, role, settings, folder, *, inferred=False):
    """Try a single adaptive contour while the outline is still in canvas space.

    Compare rasterized support at source resolution. The previous drawing can
    already be clipped. Reject even a smaller net error if it cuts into any
    previously covered ink. Changing the settings is one reversible edit.
    """
    initial = await topology(session, mesh)
    before = len(np.unique(initial[2]))
    if before < (46 if role == "fringe" else 20):
        return
    r = row["rect"]
    adaptive = inferred or role in {"trim", "drape"}
    if adaptive:
        points = initial[0][initial[2]]
        step = np.linalg.norm(points[:, 0] - points[:, 1], axis=1)
        if before < 80 or (before < 160 and np.median(step) >= 3):
            return
    origin = np.array([r["left"], r["top"]])
    with Image.open(folder / row["image"]["path"]) as image:
        alpha = np.asarray(image.convert("RGBA").getchannel("A"))
        scale = np.array(image.size) / [r["width"], r["height"]]

    def missing(data):
        vertices, faces, _ = data
        return (alpha >= 8) & ~coverage((vertices - origin) * scale, faces, alpha.shape)

    old = missing(initial)
    state = (await session.call("workspace_inspect", {"scope": "project"}))[0]
    result = dict(
        mesh=mesh,
        role=role,
        before=before,
        removed=0,
        missing_before=int(old.sum()),
        missing_after=int(old.sum()),
    )
    choices = [settings]
    if adaptive:
        span = max(r["width"], r["height"])
        result.update(inferred=inferred, edge_median_px=round(float(np.median(step)), 3))
        choices.append(
            dict(
                settings,
                outerMargin=round(min(span * 0.072, 14), 2),
                wrap=round(min(span * 0.14, 64), 2),
                maxEdgeDistance=round(float(np.clip(span / 9, 6, 120)), 2),
            )
        )
    for changes in choices:
        await apply(
            session,
            [dict(operation="layer_mesh_update", request=dict(layer_id=key, changes=changes))],
            "按材质简化饰件和细节轮廓",
        )
        proposed = await topology(session, mesh)
        after = len(np.unique(proposed[2]))
        new = missing(proposed)
        interior = len(proposed[0]) - after
        support = not adaptive or role not in {"fringe", "drape"} or interior >= 2
        if (
            support
            and after < before
            and not (new & ~old).any()
            and len(np.unique(proposed[1])) == len(proposed[0])
        ):
            result.update(
                removed=before - after,
                missing_after=int(new.sum()),
                interior=interior,
                settings=changes,
            )
            return result
    await session.write("history", {"node_id": state["history_node_id"]}, op="checkout")
    restored = await topology(session, mesh)
    if not all(np.array_equal(a, b) for a, b in zip(initial, restored, strict=True)):
        raise ValueError(f"{key} 饰件轮廓回退失败")
    result["retained"] = "coverage" if (new & ~old).any() else "topology"
    return result


async def prepare_contours(session, layers, planning, body, folder):
    """Use the pristine geometry, before the first deformer or physics step."""
    from .flow_mesh import spine_points
    from .material_motion import classify, read_materials
    from .part_controls import _base_meshes

    alphas, guides = planning
    meshes = await _base_meshes(session)
    targets = {
        k: g
        for k, g in guides.items()
        if g["role"] in {"mantle", "lock", "curl", "ribbon", "train"}
    }
    for k, r in body.items():
        if r["kind"] in {"pleat", "train"}:
            targets.setdefault(k, dict(role=r["kind"]))
    report = {}
    materials = read_materials(list(layers.values()), folder)
    for key, layer in layers.items():
        if key in targets or key not in meshes:
            continue
        tags = set(layer.get("tags", ()))
        infer = (
            key not in materials
            and not body.get(key)
            and not layer.get("variant")
            and ({"hair", "front"} <= tags or bool(tags & {"ribbon", "rigid"}))
        )
        material = materials.get(key)
        if infer:
            material = classify(layer, {"profile": "ribbon"} if "ribbon" in tags else {})
        choice = _detail_settings(layer, material, body.get(key, {}))
        if choice:
            detail = await _compact_detail(
                session, key, meshes[key]["target"][5:], layer, *choice, folder, inferred=infer
            )
            if detail:
                report[key] = detail
    names = {k: meshes[k]["target"][5:] for k in targets}
    rest = {m: (await topology(session, m))[0] for m in names.values()}
    await compact_boundaries(session, meshes, layers, targets, folder, rest)
    edits = []
    for key, g in targets.items():
        mesh = names[key]
        report[key] = dict(
            mesh=mesh, role=g["role"], before=g["boundary_before"], removed=g["boundary_removed"]
        )
        if g["role"] not in {"mantle", "lock", "curl"}:
            continue
        v, tri, _ = await topology(session, mesh)
        rect = layers[key]["rect"]
        points = spine_points(v, tri, (rect["width"], rect["height"]), alphas[key], rect=rect)
        report[key]["spine_inserted"] = g["spine_inserted"] = len(points)
        if len(points):
            anchors = [dict(x=float(x), y=float(y)) for x, y in points]
            for action, kwargs in (("add_points", dict(anchors=anchors)), ("retriangulate", {})):
                edits.append(
                    dict(
                        operation="canvas_topology", request=dict(id=mesh, action=action, **kwargs)
                    )
                )
    for i in range(0, len(edits), 24):
        await apply(session, edits[i : i + 24], "沿原画发流布置中线")
    return report
