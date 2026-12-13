"""Bind a fitted bust and layered clothing from reviewed support curves.

The two attached edges stay sewn. A lobe lifts first and changes breadth
on the next joint. A hard clasp follows the cloth at its centre as a unit.
"""

from __future__ import annotations

import itertools

import numpy as np

from .flow_mesh import apply, topology
from .follow_through import _chain, _driver
from .material_motion import _inputs, _links
from .streamer import _ratio, _smooth


def _field(points, plan, kind, box):
    left, _top, right, _bottom = box
    x, y = points.T
    upper = np.asarray(plan["upper_px"])
    lower = np.asarray(plan["lower_px"])
    start = np.interp(x, *upper.T)
    stop = np.interp(x, *lower.T)
    h = float(np.median(lower[:, 1] - np.interp(lower[:, 0], *upper.T)))
    width = right - left
    u = np.clip(2 * (x - left) / width - 1, -1, 1)
    depth = (y - start) / np.maximum(1.0, stop - start)
    # Stay attached at the central placket and at the underarm. The
    # support follows both shaped cups rather than a rectangular cage.
    bulge = (0.20 + 0.80 * _smooth(np.abs(u) / 0.39)) * (
        1 - 0.5 * _smooth((np.abs(u) - 0.77) / 0.26)
    )
    if kind == "bodice":
        envelope = _smooth((depth - 0.095) / 0.45) * _smooth((0.94 - depth) / 0.33)
        a = envelope * bulge
    else:
        # An overlaid fan/ruffle clears the neckline freely and is
        # attached at its lower brooch. Keep its own silhouette.
        a = _smooth((1.93 - depth) / 1.05) * (0.69 + 0.31 * bulge)
    return np.column_stack((h * 0.069 * a, -h * 0.161 * a, h * 0.119 * a * np.tanh(4.2 * u)))


def _limit(features, points, tri):
    """Bound combined derivatives on skinny triangles without muting an entire panel."""
    v = points[tri]
    x, y = v[:, :, 0], v[:, :, 1]
    area = _ratio(points, tri)
    use = np.abs(area) > 1e-7
    ids = tri[use]

    def difference(a):
        return (np.roll(a, -1, axis=1) - np.roll(a, 1, axis=1))[use] / area[use, None]

    field = features.copy()
    # Both lateral modes can be active. Share the gradient budget between them.
    for _ in range(42):
        changed = False
        for n, limits in [
            (difference(y), np.array([0.17, 0.54, 0.33])),
            (-difference(x), np.array([0.2, 0.45, 0.36])),
        ]:
            grad = np.einsum("ij,ijk->ik", n, field[ids])
            for k in np.where(np.any(np.abs(grad) > limits + 1e-5, axis=1))[0]:
                normal = n[k]
                value = normal @ field[ids[k]]
                field[ids[k]] -= np.outer(
                    normal, (value - np.clip(value, -limits, limits)) / (normal @ normal)
                )
                changed = True
        if not changed:
            break
    return field


async def setup(session, plan):
    """Disengage the broad top-garment preset before allocating local channels."""
    if not plan:
        return
    stack = (await session.call("modifier", {}, op="stack"))[0]["entries"]
    for row in stack:
        if row["type"] == "body.bust" and row["enabled"]:
            await session.write("modifier", {"id": row["id"], "enabled": False}, op="enable")
    edits = []
    for axis, label in zip(
        ("ParamBustX", "ParamBustY", "ParamBustSpread"), ("侧移", "起伏", "开合"), strict=True
    ):
        edits.append(
            {
                "operation": "parameter_create",
                "request": {
                    "parameter_id": axis,
                    "name": "胸衣 · " + label,
                    "min": -1,
                    "max": 1,
                    "default": 0,
                },
            }
        )
    await apply(session, edits, "独立胸衣 · 侧移、起伏与开合")


async def bind(session, plan, meshes, body, params, materials, profile):
    axes = ["ParamBustX", "ParamBustY", "ParamBustSpread"]
    if not set(axes) <= params.keys():
        raise ValueError("胸衣缺少独立控制轴")
    base = meshes[plan["layer"]]["target"][5:]
    box = body[base]["rest_box"]
    edits = []
    stats = {}
    candidates = []
    for key in [plan["layer"], *plan["attachments"]]:
        mesh = meshes[key]["target"][5:]
        info = body[mesh]
        target = "mesh:" + mesh
        item = (await session.call("workspace_inspect", {"target": target}))[0]
        if item["axes"]:
            raise ValueError(f"{key} 已有网格级控制，请复核胸衣挂载")
        v, t, _ = await topology(session, mesh)
        v = (v - v.min(0)) / np.ptp(v, axis=0)
        left, top, right, bottom = info["rest_box"]
        size = np.array([right - left, bottom - top])
        points = v * size + [left, top]
        if len(v) > 256:
            raise ValueError(f"{key} 网格过密，需按接缝拆分")
        rigid = materials.get(key) in ("rigid", "flower", "chain")
        if rigid:
            center = (points.min(0) + points.max(0)) / 2
            field = np.tile(_field(center[None, :], plan, info["kind"], box), (len(v), 1))
        else:
            field = _limit(_field(points, plan, info["kind"], box), points, t)
        raw = _ratio(points, t)
        good = np.abs(raw) > 1e-7
        keys = []
        ratios = []
        for mode in itertools.product((-1, 0, 1), repeat=3):
            if not any(mode):
                continue
            dx, dy, dw = field.T
            delta = np.column_stack((mode[0] * dx + mode[2] * dw, mode[1] * dy))
            ratios.append(float(np.min(_ratio(points + delta, t)[good] / raw[good])))
            keys.append((mode, delta / size))
        candidates.append((mesh, target, v, keys, raw, good, t, size))
        stats[mesh] = {
            "layer": key,
            "rigid": rigid,
            "excursion_px": np.max(abs(field), axis=0).round(4).tolist(),
            "min_area_ratio": min(ratios),
        }
    for gain in (1.0, 0.88, 0.74, 0.62, 0.5):
        minimum = 1.0
        for mesh, target, v, keys, raw, good, t, size in candidates:
            minimum = min(
                minimum,
                min(
                    float(np.min(_ratio((v + delta * gain) * size, t)[good] / raw[good]))
                    for _, delta in keys
                ),
            )
        if minimum > 0.22:
            break
    else:
        raise ValueError("组合姿态压扁了胸衣网格，需复核布点")
    for mesh, target, v, keys, raw, good, t, size in candidates:
        edits.append(
            {
                "operation": "keyform_apply",
                "request": {
                    "changes": [{"op": "seed", "target": target, "key": dict.fromkeys(axes, 0)}]
                },
            }
        )
        changes = []
        for mode, delta in keys:
            operations = []
            for start in range(0, len(v), 16):
                ids = list(range(start, min(start + 16, len(v))))
                operations.append(
                    {
                        "type": "landmarks",
                        "selection": {"indices": ids},
                        "from": v[ids].tolist(),
                        "to": (v[ids] + gain * delta[ids]).tolist(),
                    }
                )
            changes.append(
                {
                    "target": target,
                    "key": dict(zip(axes, mode, strict=True)),
                    "operations": operations,
                }
            )
        edits.append({"operation": "rig_deform", "request": {"changes": changes}})
    await apply(session, edits, "胸衣双侧受力与刚性饰件 · 组合关键形")
    intensity = {"dancer": 1.0, "lively": 0.84, "calm": 0.65}[profile]
    lateral = _inputs(
        [
            ("ParamBodyAngleX", "x", -44),
            ("ParamAngleX", "x", -25),
            ("ParamBodyAngleZ", "angle", -18),
            ("ParamAngleZ", "angle", -13),
        ],
        params,
    )
    # Stagger vertical lift and breadth. Driving both from the end of
    # a stiff spring pins the output at the limits during repeated nods.
    lift = _inputs(
        [
            ("ParamAngleY", "x", 44.9),
            ("ParamBodyAngleY", "x", 24.9),
            ("ParamBodyLean", "x", -8.45),
            ("ParamSkelCrouch", "x", -16.3),
            ("ParamSkelHop", "x", 5.45),
        ],
        params,
    )
    await _chain(
        session,
        base,
        "BustWaterX",
        "胸衣 · 侧向惯性",
        lateral,
        _links([6.2, 6.6], 0.79, 0.86, 0.84),
        [_driver(axes[0], 2, 0.82 * intensity)],
        11,
    )
    await _chain(
        session,
        base,
        "BustWaterY",
        "胸衣 · 起伏和受力变化",
        lift,
        _links([7.14], 0.903, 0.915, 0.743) + _links([10.81], 0.95, 0.768, 0.93),
        [_driver(axes[1], 1, 1.115 * intensity), _driver(axes[2], 2, 0.856 * intensity)],
        14,
    )
    return {
        "groups": ["BustWaterX", "BustWaterY"],
        "errors": {},
        "mesh_targets": list(stats),
        "surfaces": stats,
        "axes": axes,
        "panel_gain": gain,
        "keys": 27,
        "min_area_ratio": minimum,
    }
