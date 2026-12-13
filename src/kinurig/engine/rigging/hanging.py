"""Articulate single-stem ornaments. Keep cords, fastenings and weights distinct."""

import numpy as np
from PIL import Image

from .flow_mesh import apply, spine_points, topology
from .follow_through import _turn_drop
from .material_motion import _axis


def hanging_profile(layer, assets):
    """Locate a narrow, continuous suspension above a broader weight, in art space."""
    from scipy.ndimage import median_filter

    rect = layer["rect"]
    if rect["height"] < 1.8 * rect["width"] or "ear" in layer.get("tags", []):
        return None
    with Image.open(assets / layer["image"]["path"]) as image:
        mask = np.asarray(image.convert("RGBA"))[:, :, 3] >= 96
    y, x = np.nonzero(mask)
    if not len(x) or np.ptp(y) < 36:
        return None
    mask = mask[y.min() : y.max() + 1, x.min() : x.max() + 1]
    h, w = mask.shape
    # Detached decorations in the same layer do not share one suspension.
    if not mask.any(1).all():
        return None
    width = w - mask.argmax(1) - mask[:, ::-1].argmax(1)
    width = median_filter(width, size=2 * (h // 100) + 1)
    tail = np.median(width[int(h * 0.78) : int(h * 0.94)])
    narrow = (width > 0) & (width < tail * 0.66) & (mask.sum(1) >= width * 0.55)
    runs = np.flatnonzero(np.diff(np.pad(narrow, 1))).reshape(-1, 2)
    if not len(runs) or tail < 3:
        return None
    a, b = max(runs, key=lambda pair: pair[1] - pair[0])
    if a > h * 0.36 or b - a < h * 0.26 or not h * 0.35 < b < h * 0.82:
        return None
    # Keep the branching loop fixed. Each pivot is on the center of the stem.
    pivots = []
    for frac in (0.06, 0.72, 0.98):
        row = min(b - 1, round(a + frac * (b - a)))
        xx = np.flatnonzero(mask[row])
        pivots.append([float((xx.mean() + 0.5) / w), float((row + 0.5) / h)])
    return {"pivots": pivots, "stem": [float(a / h), float(b / h)]}


def _bend(mesh, v, size, profile, sign, *, primary=False):
    w, h = size
    span = np.ptp(v, axis=0)
    origin = v.min(0)
    ratio = h * span[0] / (w * span[1])
    ops = []
    # Work from the bead back up the string so each subsequent turn also
    # carries all distal joints. There is no hinge within the weight itself.
    for point, degrees in reversed(list(zip(profile["pivots"], [9, -5, -11], strict=True))):
        pivot = (origin + span * point).tolist()
        section = _turn_drop("mesh:" + mesh, pivot, ratio, sign, degrees)
        for op in section["operations"]:
            op["selection"] = {"indices": np.flatnonzero(v[:, 1] > pivot[1]).tolist()}
            ops.append(op)
    if primary:
        # This mount carried both the original whole-drop arc and the lag.
        # Rotate the whole free length, leaving the knot above it attached.
        hinge = profile["pivots"][0]
        pivot = (origin + span * hinge).tolist()
        angle = 18 / (1 - 0.65 * profile["stem"][0])
        turn = _turn_drop("mesh:" + mesh, pivot, ratio, sign, angle)
        for op in turn["operations"]:
            op["selection"] = {"indices": np.flatnonzero(v[:, 1] > pivot[1]).tolist()}
            ops.append(op)
    return {"target": "mesh:" + mesh, "value": sign, "operations": ops}


async def _articulate(session, plans, sizes, features):
    from .part_controls import _base_meshes

    mounts = await _base_meshes(session)
    drivers = {r["mesh"]: r for r in features.get("garment_motion", [])}
    common = []
    for mesh, profile in plans.items():
        v, tri, edges = await topology(session, mesh)
        inside = len(np.unique(tri)) - len(np.unique(edges))
        if inside < profile["anchors"] or len(np.unique(edges)) != profile["rim"]:
            raise ValueError(f"垂饰网格轮廓或中线发生变化 {mesh}")
        profile.update(interior=inside, triangles=len(tri))
        driver = drivers.get(mesh)
        mount = mounts[profile["layer"]].get("parentId", "")
        if not driver or not mount.startswith("Warp_Swing_modifier:SilkTipCage"):
            common.extend(_bend(mesh, v, sizes[mesh], profile, s) for s in (-1, 1))
            continue
        # A normalized arc on a very narrow cage converts lateral lag to
        # vertical stretch. Retain its five-link driver, replace only the arc.
        await session.write(
            "keyform_apply",
            {
                "changes": [
                    {"op": "reset", "target": "warp:" + mount, "to": "default", "all_keys": True}
                ]
            },
        )
        w, h = sizes[mesh]
        span = np.ptp(v, axis=0)
        pivot = v.min(0) + span * profile["pivots"][-1]
        ratio = h * span[0] / (w * span[1])
        selection = {"indices": np.flatnonzero(v[:, 1] > pivot[1]).tolist()}
        lag = [_turn_drop("mesh:" + mesh, pivot.tolist(), ratio, s, 8) for s in (-1, 1)]
        for shape in lag:
            for op in shape["operations"]:
                op["selection"] = selection
        driver.update(root_pin=profile["pivots"][-1][1], angle=8, mode="hinge")
        axis = driver["parameter"]
        await _axis(session, axis, "垂饰末梢 · " + profile["layer"], lag)
        turns = [_bend(mesh, v, sizes[mesh], profile, s, primary=True) for s in (-1, 1)]
        for end in (0, -1, 1):
            await _axis(
                session,
                "ParamPendantArc",
                "垂饰挂点旋转",
                [dict(s, key={axis: end}) for s in turns],
            )
    for start in range(0, len(common), 64):
        await _axis(session, "ParamPendantArc", "垂饰挂点旋转", common[start : start + 64])


async def bind_hanging(session, layers, controls, features, manifest):
    materials = features.get("material_motion", {})
    eligible = set(materials.get("hanging_pivots", []))
    if not eligible:
        return
    rows = {row["id"]: row for row in layers if row.get("id")}
    edits, plans, sizes = [], {}, {}
    for part in controls:
        mesh = part["mesh"]
        layer = part["layer"]
        if mesh not in eligible or part["profile"] not in ("cord", "ribbon"):
            continue
        row = rows[layer]
        if materials["surfaces"][mesh]["material"] != "chain":
            continue
        profile = hanging_profile(row, manifest.parent)
        if profile is None:
            continue
        sizes[mesh] = (row["rect"]["width"], row["rect"]["height"])
        v, tri, edges = await topology(session, mesh)
        points = spine_points(v, tri, sizes[mesh])
        depth = (points[:, 1] - v[:, 1].min()) / np.ptp(v[:, 1])
        points = points[depth >= profile["stem"][0]]
        profile.update(layer=layer, anchors=len(points), rim=len(np.unique(edges)))
        plans[mesh] = profile
        if len(points):
            anchors = [{"x": float(x), "y": float(y)} for x, y in points]
            for action, options in (("add_points", {"anchors": anchors}), ("retriangulate", {})):
                edits.append(
                    {
                        "operation": "canvas_topology",
                        "request": dict(id=mesh, action=action, **options),
                    }
                )
    if not plans:
        return
    for start in range(0, len(edits), 32):
        await apply(session, edits[start : start + 32], "沿吊绳与穗芯布点")
    await _articulate(session, plans, sizes, features)
    for e in (await session.call("modifier", {}, op="stack"))[0]["entries"]:
        if e["type"] == "simulation" and e["enabled"] and not e["effective_enabled"]:
            await session.write("simulation", {"id": e["config"]["id"]}, op="bake")
    materials["articulated"] = plans
    if manifest.with_name("backing-plates.json").is_file():
        from ..artprep.occlusion import verify_backings

        proof = verify_backings(manifest)
        await _shadows(session, plans, rows, controls, materials["surfaces"], proof["rules"])


async def _shadows(session, plans, rows, controls, surfaces, rules):
    # Explicit, registered occlusion edges only. A face, hand or another
    # accessory inside the bounding rectangle is not a cloth receiver.
    cloth = {
        v["layer"]: k
        for k, v in surfaces.items()
        if v["material"] in {"fabric", "fitted", "ruffle"}
    }
    for mesh, item in plans.items():
        receivers = list(
            dict.fromkeys(
                cloth[r["target"]]
                for r in rules
                if item["layer"] in r["behind"] and r["target"] in cloth and r.get("overlap", 0) > 0
            )
        )
        if not receivers:
            continue
        distance = float(np.clip(rows[item["layer"]]["rect"]["height"] * 0.026, 1, 60))
        cfg = {
            "name": "垂饰投影 · " + item["layer"],
            "casters": [mesh],
            "receivers": receivers,
            "receiversByCaster": {mesh: receivers},
            "distance": distance,
            "opacityOverride": 0.45,
            "softnessOverride": max(1.0, distance * 0.27),
            "rootPinning": 0.24,
            "parallax": 1.0,
            "placement": "ABOVE_FACE",
            "skipCoveredCasters": False,
        }
        await session.write(
            "modifier",
            {
                "type": "shadow.cast",
                "config": cfg,
                "targets": [{"kind": "mesh", "id": k} for k in [mesh, *receivers]],
            },
            op="add",
        )
        item["receivers"] = receivers
    stack = (await session.call("modifier", {}, op="stack"))[0]["entries"]
    parts = {p["mesh"]: p for p in controls}
    for mesh, item in plans.items():
        if not item.get("receivers"):
            continue
        (entry,) = [
            e
            for e in stack
            if e["type"] == "shadow.cast"
            and e["effective_enabled"]
            and e["config"]["casters"] == [mesh]
            and e["config"]["receivers"] == item["receivers"]
        ]
        item["cast"] = entry["id"]
        added = {
            d["id"]
            for d in entry["contributions"]
            if d["kind"] == "mesh" and d["change"] == "added"
        }
        for key in [mesh, *item["receivers"]]:
            token = ("cast:" if key == mesh else "merged:") + key
            target = "modifier:" + entry["id"] + ":" + token.encode().hex()
            if target not in added:
                raise ValueError(f"没有生成相应的衣料投影 {key}")
            if key in parts:
                parts[key].setdefault("dependent_meshes", []).append(target)
