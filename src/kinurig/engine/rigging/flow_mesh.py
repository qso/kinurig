"""Rest-space topology for hanging materials, via the external editor's document API."""

import itertools

import numpy as np


def outline_edits(surfaces, layers, guides=None):
    edits = []
    for surface in surfaces.values():
        if surface["role"] not in ("train", "mantle", "curl", "lock", "ribbon"):
            continue
        layer = surface["layer"]
        width, height = layers[layer]
        cloth = surface["role"] == "train"
        span = max(width, height)
        # Scale with the length of the panel, not the perimeter of its alpha.
        step = float(np.clip(span / (11 if cloth else 12), 12, 86 if cloth else 53))
        margin = round(min(step * 0.22, min(width, height) * 0.08), 2)
        guide = (guides or {}).get(layer, {})
        if surface["role"] == "ribbon":
            step = guide.get("outline_px") or float(
                np.clip(guide.get("arc_px", height) / 14, 10, 64)
            )
            margin = round(float(np.clip(guide.get("width_px", width) * 0.17, 1.0, step * 0.17)), 2)
        fan = guide.get("fan")
        if fan and not cloth and len(fan["ends"]) > 1:
            # Do not let the contour offset weld separated ends. Keep the
            # minimum sampling interval on long, narrow leaves.
            tips = sorted(e["tip"][0] for e in fan["ends"])
            gap = min(np.diff(tips)) * width
            margin = round(min(margin, max(1.2, gap * 0.11)), 2)
        settings = {
            "outerMargin": margin,
            "maxEdgeDistance": round(float(step), 2),
            "interiorDensity": 42 if surface["role"] == "ribbon" else 78 if cloth else 60,
            "wrap": round(
                min((2.35 if surface["role"] == "ribbon" else 1.6) * margin, step * 0.38), 2
            ),
            "edgeMode": "SINGLE",
        }
        if surface["role"] in {"lock", "curl", "mantle"}:
            # The silhouette is not a tracing of each AA pixel. Suppress fine
            # edge noise before sampling while keeping registered forks open.
            settings.update(
                maxEdgeDistance=round(min(122.0, step * 1.7), 2),
                wrap=round(min(64.0, settings["wrap"] * 3.75), 2),
                outerMargin=round(margin * 1.6, 2),
            )
        edits.append(
            {"operation": "layer_mesh_update", "request": {"layer_id": layer, "changes": settings}}
        )
    return edits


async def apply(session, edits, summary):
    if edits:
        return await session.write("workspace_apply_edits", {"edits": edits, "summary": summary})


async def paired_axes(session, first, second, params):
    """Author both modes in one editor transaction, including their mixed extrema.

    Seeding another axis on an already deformed surface can re-sample the
    other channel. Build every slice from the same neutral coordinate. Some
    targets only have a primary mode, e.g. a single tip with no fork.
    """
    by_target = {}
    edits = []
    for axis, title, shapes in (first, second):
        if not shapes:
            continue
        if axis not in params:
            edits.append(
                {
                    "operation": "parameter_create",
                    "request": {
                        "parameter_id": axis,
                        "name": title,
                        "min": -1,
                        "max": 1,
                        "default": 0,
                    },
                }
            )
        for shape in shapes:
            modes = by_target.setdefault(shape["target"], {})
            moves = modes.setdefault(axis, {})
            moves.setdefault(shape["value"], []).extend(shape["operations"])

    seeds, changes = [], []
    for target, modes in by_target.items():
        existing = (await session.call("workspace_inspect", {"target": target}))[0]["axes"]
        if modes.keys() & existing.keys():
            raise ValueError(f"不能重复写入已有的运动关键形 {target}")
        zero = {a: params.get(a, {}).get("default", 0) for a in existing}
        zero.update(dict.fromkeys(modes, 0))
        seeds.append({"op": "seed", "target": target, "key": zero})
        for values in itertools.product(*[(0, *moves) for moves in modes.values()]):
            if not any(values):
                continue
            pose = dict(zip(modes, values, strict=True))
            ops = [op for axis, value in pose.items() if value for op in modes[axis][value]]
            for offset in range(0, len(ops), 16):
                changes.append(
                    {
                        "target": target,
                        "key": {**zero, **pose},
                        "operations": ops[offset : offset + 16],
                    }
                )
    for operation, rows in (("keyform_apply", seeds), ("rig_deform", changes)):
        for offset in range(0, len(rows), 64):
            edits.append(
                {"operation": operation, "request": {"changes": rows[offset : offset + 64]}}
            )
    await apply(session, edits, first[1] + " · 完整组合关键形")


async def topology(session, mesh):
    data = []
    for section, count in (
        ("vertices", "vertex_count"),
        ("triangles", "triangle_count"),
        ("outline", "outline_edge_count"),
    ):
        rows = []
        while True:
            page, _ = await session.call(
                "workspace_call",
                {"target": "mesh:" + mesh, "section": section, "offset": len(rows), "limit": 4096},
                operation="mesh_get_topology",
            )
            rows.extend(page["items"])
            if len(rows) == page[count]:
                break
            if not page["items"] or len(rows) > page[count]:
                raise ValueError(f"Incomplete {section} for {mesh}")
        data.append(np.array(rows) if section == "outline" else np.array(rows)[:, 1:])
    return tuple(data)


def _spines(mask, spacing):
    """Follow medial paths, pruning boundary chatter and keeping substantial forks.

    Shortest paths cost more near a side wall. Starting from the farthest
    uncovered tip keeps the main vein continuous across a Y intersection.
    """
    import cv2
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    clearance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    y, x = np.nonzero(mask)
    xy = np.column_stack((x, y))
    index = np.full(mask.shape, -1, dtype=np.int32)
    index[y, x] = np.arange(len(x))
    src, dst, dist = [], [], []
    radii = clearance[y, x]
    # Cap the preferred wall distance so a broad sheet retains direct paths.
    cost = 1 + 3 / (0.18 + np.minimum(radii / spacing, 1.3)) ** 2
    for dx, dy in ((1, 0), (0, 1), (-1, 1), (1, 1)):
        neighbor = index[y + dy, x + dx]
        a = np.flatnonzero(neighbor >= 0)
        b = neighbor[a]
        src.append(a)
        dst.append(b)
        dist.append((cost[a] + cost[b]) * np.hypot(dx, dy))
    graph = coo_matrix(
        (np.concatenate(dist), (np.concatenate(src), np.concatenate(dst))),
        shape=(len(x), len(x)),
    ).tocsr()
    # A stray alpha island above a lock must not steal its only root.
    # Keep a separate medial tree for each significant disconnected lobe.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    area = stats[:, cv2.CC_STAT_AREA]
    components = labels[y, x]
    roots = []
    for i in range(1, count):
        if area[i] < max(4, area[1:].max() * 0.0025):
            continue
        ids = np.flatnonzero(components == i)
        roots.append(ids[np.argmax(np.minimum(radii[ids], spacing) - 0.54 * y[ids])])
    if not roots:
        return [], clearance
    _, prev, _ = dijkstra(
        graph, directed=False, indices=roots, min_only=True, return_predecessors=True
    )
    # Path length in physical units, distinct from the wall-avoidance cost.
    usable = (prev >= 0) & (radii >= max(2, spacing * 0.14))
    paths = []
    covered = np.zeros_like(mask)
    while usable.any() and len(paths) < 10:
        tip = int(np.argmax(np.where(usable, y + 0.45 * radii, -np.inf)))
        path = []
        while tip >= 0 and not covered[y[tip], x[tip]]:
            path.append(tip)
            tip = prev[tip]
        if not path:
            break
        pts = xy[path[::-1]]
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        if length[-1] >= 1.8 * spacing:
            paths.append((pts, length))
        # Ignore minor scallops on the same lock. On a wide sheet this
        # excludes short paths ending on an edge of the crown.
        for point, radius in zip(pts, radii[path[::-1]], strict=True):
            cv2.circle(covered, tuple(point), int(max(spacing * 0.78, radius * 1.2)), 1, -1)
        usable &= covered[y, x] == 0
    return paths, clearance


def spine_points(vertices, triangles, size, alpha=None, *, rect=None):
    """Return interior anchors in mesh rest space; never grow the outline."""
    import cv2
    from scipy.ndimage import gaussian_filter1d

    box = np.ptp(vertices, axis=0)
    extent = box if rect is not None else np.array(size)
    scale = 480 / max(extent)
    dims = np.maximum(2, np.round(extent * scale)).astype(int)
    origin = vertices.min(axis=0)
    xy = (vertices - origin) * dims / box + 3
    mask = np.zeros(tuple((dims + 7)[::-1]), dtype=np.uint8)
    for face in np.rint(xy[triangles]).astype(np.int32):
        cv2.fillConvexPoly(mask, face, 1)
    if alpha is not None:
        # Inset into the ink, never into a transparent bridge introduced
        # by the automatic outline. Preserve a support at fine AA fringes.
        if rect is None:
            ink = cv2.resize(alpha, tuple(dims), interpolation=cv2.INTER_AREA)
        else:
            # Before the first warp the vertices are exact canvas coordinates.
            # A padded, oblique lock can sit far off its outline box centre.
            scale_image = (dims / box) * np.array(size) / alpha.shape[::-1]
            t = (np.array([rect["left"], rect["top"]]) - origin) * dims / box
            ink = cv2.warpAffine(alpha, np.c_[np.diag(scale_image), t], tuple(dims))
        support = cv2.dilate(np.uint8(ink >= 80), np.ones((3, 3), np.uint8))
        mask[3 : 3 + dims[1], 3 : 3 + dims[0]] &= support
        mask[3 + dims[1] :, :] = 0
        mask[:, 3 + dims[0] :] = 0
        if not mask.any():
            return np.empty((0, 2))
    spacing = np.clip(max(size) / 19, 10, 25) * scale
    paths, clearance = _spines(mask, spacing)
    points = []
    seeds = list(xy)
    for pts, length in paths:
        path = gaussian_filter1d(pts.astype(float), max(1, spacing / 6), axis=0, mode="nearest")
        for distance in np.arange(0.36 * spacing, length[-1], spacing * 0.80):
            idx = np.searchsorted(length, distance)
            p = path[idx]
            x, y = np.rint(p).astype(int)
            if clearance[y, x] < max(2.8, spacing * 0.19):
                continue
            if np.linalg.norm(np.array(seeds) - p, axis=1).min() < spacing * 0.39:
                continue
            seeds.append(p)
            points.append((p - 3) * box / dims + origin)
    return np.array(points).reshape(-1, 2)


async def add_spines(session, surfaces, layers, alphas=None):
    edits = []
    counts = {}
    for mesh, row in surfaces.items():
        if row["role"] not in ("mantle", "lock", "curl"):
            continue
        v, tri, _ = await topology(session, mesh)
        key = row["layer"]
        points = spine_points(v, tri, layers[key], (alphas or {}).get(key))
        if not len(points):
            continue
        anchors = [{"x": float(x), "y": float(y)} for x, y in points]
        counts[mesh] = len(points)
        for action, options in (("add_points", {"anchors": anchors}), ("retriangulate", {})):
            edits.append(
                {"operation": "canvas_topology", "request": dict(id=mesh, action=action, **options)}
            )
    for start in range(0, len(edits), 32):
        await apply(session, edits[start : start + 32], "沿发流补中线并重新连边")
    return counts


def _forks(vertices, triangles):
    """Find sustained gaps between two occupied strips.

    Reconnected strips are not separate drawables. Give them a compact
    weight with zero displacement at both junctions instead of tearing UVs.
    """
    import cv2

    v = (vertices - vertices.min(0)) / np.ptp(vertices, axis=0)
    mask = np.zeros((161, 161), np.uint8)
    for face in np.rint(v[triangles] * 160).astype(np.int32):
        cv2.fillConvexPoly(mask, face, 1)
    gaps = np.zeros_like(mask)
    for y in range(62, len(mask)):
        runs = np.flatnonzero(np.diff(np.pad(mask[y], 1))).reshape(-1, 2)
        for (a, b), (c, d) in itertools.pairwise(runs):
            if min(b - a, d - c) >= 6 and c - b >= 5:
                gaps[y, b:c] = 1
    _, labels, stats, _ = cv2.connectedComponentsWithStats(gaps)
    result = []
    for k, (_, top, _, height, _) in enumerate(stats[1:], 1):
        if height < 14:
            continue
        y = int(top + height // 2)
        xs = np.flatnonzero(labels[y] == k)
        if not len(xs):
            continue
        a, b = int(xs[0]), int(xs[-1])
        lo = np.flatnonzero(mask[y, :a] == 0)
        hi = np.flatnonzero(mask[y, b + 1 :] == 0)
        left = (int(lo[-1]) + 1 if len(lo) else 0) + a
        right = b + 1 + (int(hi[0]) + b + 1 if len(hi) else len(mask))
        radius = min(height * 0.5, (right - left) * 0.23) / 160
        result.append(
            {
                "start": float(top / 160),
                "end": min(1.0, float((top + height) / 160)),
                "centers": [[left / 320, y / 160], [right / 320, y / 160]],
                "radius": float(radius),
            }
        )
    return sorted(result, key=lambda f: -f["radius"])[:3]


async def finish_meshes(session, surfaces, layers, counts, params, guides=None):
    from .follow_through import _chain, _driver, _segments
    from .material_motion import _inputs
    from .terminal_weights import displacements, split_field, tip_field

    tips = []
    splits = []
    report = {}
    for mesh, row in surfaces.items():
        if row["role"] not in ("train", "mantle", "lock", "curl"):
            continue
        v, tri, edges = await topology(session, mesh)
        total = len(np.unique(tri))
        boundary = len(np.unique(edges))
        interior = total - boundary
        if interior < counts.get(mesh, 0):
            raise ValueError(f"Lost spine points on {mesh}")
        report[mesh] = {
            "layer": row["layer"],
            "boundary": boundary,
            "interior": interior,
            "triangles": len(tri),
            "spine": counts.get(mesh, 0),
        }
        guide = (guides or {}).get(row["layer"], {})
        fan = guide.get("fan")
        if guide:
            report[mesh]["guide"] = guide
        if row["role"] == "train" or (mesh not in counts and not fan):
            continue
        w, h = layers[row["layer"]]
        forks = [fan] if fan else _forks(v, tri)
        report[mesh]["forks"] = forks
        tip = tip_field(v, tri, (w, h))
        split = split_field(v, tri, fan, (w, h)) if fan else None
        for sign in (-1, 1):
            operations = displacements(tip, sign)
            if not operations:
                continue
            tips.append({"target": "mesh:" + mesh, "value": sign, "operations": operations})
            if split is not None:
                if ops := displacements(split, sign):
                    splits.append({"target": "mesh:" + mesh, "value": sign, "operations": ops})
                    report[mesh]["tip_difference_px"] = round(float(np.ptp(split) * w), 3)
            elif forks:
                ops = []
                for fork in forks:
                    radius = fork["radius"]
                    for side, center in zip((-1, 1), fork["centers"], strict=True):
                        ops.append(
                            {
                                "type": "translate",
                                "delta": [sign * side * radius * 0.105, 0],
                                "selection": {
                                    "center": center,
                                    "radius": radius,
                                    "feather": radius * 0.9,
                                },
                            }
                        )
                splits.append({"target": "mesh:" + mesh, "value": sign, "operations": ops})
    if tips:
        axis = "ParamLocksTips"
        split = "ParamLocksFork"
        await paired_axes(
            session, (axis, "发梢 · 随动", tips), (split, "发束 · 分叉", splits), params
        )
        outputs = [_driver(axis, 4, 1.13)]
        if splits:
            outputs.append(_driver(split, 2, 1.85))
        inputs = _inputs(
            [
                ("ParamAngleX", "x", 34),
                ("ParamBodyAngleX", "x", 12),
                ("ParamAngleY", "x", 14),
                ("ParamBodyAngleY", "x", 18),
                ("ParamAngleZ", "angle", 22),
            ],
            params,
        )
        await _chain(
            session,
            tips[0]["target"].removeprefix("mesh:"),
            "LocksEnds",
            "发梢 · 分缕",
            inputs,
            _segments(4, 0.89),
            outputs,
        )
    return report


def layer_sizes(layers):
    return {r["id"]: (r["rect"]["width"], r["rect"]["height"]) for r in layers}


async def prepare_outlines(session, layout, items, asset_dir, source_layers=None):
    """Set source sampling before any cages, solver pins or motion keys exist."""
    from ..artprep.motion_plan import read_alpha, surface_plan
    from ..artprep.strip_sections import collect_strips
    from .material_motion import read_materials, rear_flow
    from .performance import _cloth_layers

    layers = layout["layers"]
    sizes = layer_sizes(layers)
    targets = {k: {"layer": k, "role": r["role"]} for k, r in rear_flow(layers, asset_dir).items()}
    candidates = _cloth_layers(
        layers, layout["canvas"], {i["id"]: i for i in items}, read_materials(layers, asset_dir)
    )
    for layer in candidates.get("skirt", []):
        key = layer["id"]
        targets[key] = {"layer": key, "role": "train"}
    alphas, guides = {}, {}
    for layer in layers:
        key = layer["id"]
        if key in targets:
            alphas[key] = read_alpha((source_layers or {}).get(key, layer), asset_dir)
            guides[key] = surface_plan(layer, alphas[key], targets[key]["role"])
    unsealed = list(source_layers.values()) if source_layers else layers
    strips = collect_strips(
        unsealed, asset_dir, read_materials(unsealed, asset_dir), layout["canvas"]
    )
    for key, guide in strips.items():
        targets[key] = {"layer": key, "role": "ribbon"}
        guides[key] = guide
    from .body_surface import articulation, outline_policy, regions

    plan = articulation(unsealed, asset_dir)
    body = regions(layers, plan)
    edits = [
        e for e in outline_edits(targets, sizes, guides) if e["request"]["layer_id"] not in body
    ]
    for entry in layers:
        key = entry["id"]
        if key in body:
            edits.append(
                {
                    "operation": "layer_mesh_update",
                    "request": {
                        "layer_id": key,
                        "changes": outline_policy(body[key], entry["rect"]),
                    },
                }
            )
    for start in range(0, len(edits), 24):
        await apply(session, edits[start : start + 24], "按材料控制网格轮廓间距")
    return alphas, guides


async def author_terminals(session, layers, surfaces, planning):
    """Finish direct topology edits before adding any keyed ancestor cages.

    A keyed mesh edit can cause the editor to reproject its parent grids.
    Ordering the stages avoids moving committed parent control points.
    """
    from .performance import _items

    sizes = layer_sizes(layers)
    params = {p["id"]: p for p in await _items(session, "parameters")}
    alphas, guides = planning or ({}, {})
    counts = {
        m: guides[s["layer"]]["spine_inserted"]
        for m, s in surfaces.items()
        if "spine_inserted" in guides.get(s["layer"], {})
    }
    counts.update(
        await add_spines(
            session, {m: s for m, s in surfaces.items() if m not in counts}, sizes, alphas
        )
    )
    return await finish_meshes(session, surfaces, sizes, counts, params, guides)


async def bind_flow_mesh(session, layers, features, asset_dir=None, planning=None):
    from .local_response import bind_local_response
    from .performance import _items

    follow = features.get("material_motion", {}).get("follow_through", {})
    surfaces = follow.get("surfaces", {})
    if not surfaces:
        return
    params = {p["id"]: p for p in await _items(session, "parameters")}
    _, guides = planning or ({}, {})
    if asset_dir:
        follow["local_response"] = await bind_local_response(
            session,
            layers,
            surfaces,
            params,
            asset_dir,
            guides=guides,
            release=follow.get("scalp", {}).get("release"),
        )
    for entry in (await session.call("modifier", {}, op="stack"))[0]["entries"]:
        if entry["type"] == "simulation" and entry["enabled"] and not entry["effective_enabled"]:
            await session.write("simulation", {"id": entry["config"]["id"]}, op="bake")


def safer_diagonals(vertices, triangles, size):
    """Flip only internal diagonals where both new triangles have greater clearance.

    A medial sample on a very long rim-to-rim diagonal can be an interior
    point and still form a near-zero-area ear. Use document lengths here.
    """
    from collections import defaultdict

    if not len(triangles) or min(np.ptp(vertices, axis=0)) < 1e-10:
        return []
    xy = (vertices - vertices.min(0)) / np.ptp(vertices, axis=0) * size
    opposites = defaultdict(list)
    for a, b, c in triangles.tolist():
        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            opposites[tuple(sorted((u, v)))].append(w)

    def area(a, b, c):
        p, q = xy[b] - xy[a], xy[c] - xy[a]
        return p[0] * q[1] - p[1] * q[0]

    candidates = []
    for (a, b), other in opposites.items():
        if len(other) != 2:
            continue
        c, d = other
        if tuple(sorted(other)) in opposites or c == d:
            continue
        old = min(abs(area(a, b, c)), abs(area(a, b, d)))
        length = np.sum((xy[a] - xy[b]) ** 2)
        if length < 1.0 or old / length > 0.055:
            continue
        x, y = area(c, d, a), area(c, d, b)
        if x * y >= 0 or min(abs(x), abs(y)) < max(old * 2.25, 0.105 * length):
            continue
        candidates.append((old / length, (a, b), (c, d)))
    used = set()
    swaps = []
    for _, edge, adjacent in sorted(candidates):
        if not used.intersection(edge + adjacent):
            swaps.append(list(edge))
            used.update(edge + adjacent)
    return swaps


async def strengthen(session, sizes, *, retained=None):
    """Prefer a stronger rest diagonal only if the keyed poses support it.

    An apparently narrow triangle can be intentional at an elbow. PSD2Live
    checks the baked keyforms transactionally. Keep its original diagonal
    whenever one of those poses would collapse under the proposed edit.
    """
    edits = []
    stats = {}

    async def checked(batch):
        state = (await session.call("workspace_inspect", {"scope": "project"}))[0]
        try:
            await apply(session, batch, "复核长对角线与组合关键形")
        except RuntimeError as exc:
            if not any(code in str(exc) for code in ("geometry_unsafe", "topology_refused")):
                raise
            current = (await session.call("workspace_inspect", {"scope": "project"}))[0]
            if state["history_node_id"] != current["history_node_id"]:
                raise
            if len(batch) > 1:
                # A rejection rolls back the whole transaction. Locate just
                # the incompatible targets without replaying a partial edit.
                split = len(batch) // 2
                await checked(batch[:split])
                await checked(batch[split:])
            elif retained is not None:
                request = batch[0]["request"]
                retained[request["id"]] = len(request["edges"])
            return
        for edit in batch:
            req = edit["request"]
            stats[req["id"]] = len(req["edges"])

    for mesh, size in sizes.items():
        p, t, _ = await topology(session, mesh)
        edges = safer_diagonals(p, t, size)
        if edges:
            edits.append(
                {
                    "operation": "canvas_topology",
                    "request": {"id": mesh, "action": "delete_edges", "edges": edges},
                }
            )
    for start in range(0, len(edits), 20):
        await checked(edits[start : start + 20])
    return stats
