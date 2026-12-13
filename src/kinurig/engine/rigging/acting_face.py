"""Independent brow acting from the painted eye landmarks, shared by generated avatars.

The stock brow-angle and eye-form keys can both drive the lid. A dedicated
brow cage lets an expression stay readable while the tracker is blinking.
All placement is in canvas pixels. The two sides are fitted independently.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
from PIL import Image

from .flow_mesh import apply, topology
from .part_controls import _base_meshes
from .vertical_motion import _anchors

KNIT = "ParamForeheadKnit"


def _ink(layer, folder):
    """Robust painted centreline. Cropped fringe edges can leave a vertical tail."""
    with Image.open(Path(folder) / layer["image"]["path"]) as im:
        alpha = np.asarray(im.convert("RGBA").getchannel("A"), float) / 255
    if not alpha.size or alpha.max() < 0.2:
        return None
    height, width = alpha.shape
    r = layer["rect"]
    dy = r["height"] / height
    dx = r["width"] / width
    mass = alpha.sum(0)
    cols = np.flatnonzero(mass > mass.max() * 0.12)
    if len(cols) < 4:
        return None
    x = r["left"] + (cols + 0.5) * dx
    y = r["top"] + ((np.arange(height) + 0.5) * dy) @ alpha[:, cols] / mass[cols]
    # The endpoints are frequently clipped. Estimate slope through the
    # centre 60% and use a median across the usable stroke.
    mid = (x[0] + x[-1]) / 2
    span = x[-1] - x[0] + dx
    use = abs(x - mid) < 0.30 * span
    slope = float(np.polyfit(x[use] - mid, y[use], 1)[0]) if use.sum() >= 3 else 0.0
    yy, _xx = np.nonzero(alpha > alpha.max() * 0.35)
    if not len(yy):
        return None
    return {
        "cx": float(mid),
        "cy": float(np.median(y[use])),
        "slope": slope,
        "width": float(span),
        "height": float((np.ptp(yy) + 1) * dy),
        "top": float(r["top"] + (np.quantile(yy, 0.045) + 0.5) * dy),
    }


def _pairs(layers, folder, meshes):
    result = {}
    for side in ("left", "right"):
        items = [
            (layer, set(layer.get("tags", [])))
            for layer in layers
            if layer.get("id") in meshes
            and not layer.get("variant")
            and layer.get("visible", True)
            and side in layer.get("tags", [])
        ]

        def part(needle, items=items):
            options = [layer for layer, tags in items if needle <= tags and "lower" not in tags]
            return max(options, key=lambda layer: layer["rect"]["width"], default=None)

        brow = part({"brow"})
        eye = part({"eye", "white"})
        lash = part({"eye", "lash"})
        if not all([brow, eye, lash]):
            return {}
        ink, white, line = (_ink(layer, folder) for layer in [brow, eye, lash])
        if not all([ink, white, line]) or ink["width"] < white["width"] * 0.26:
            return {}
        if ink["cy"] >= white["cy"] or abs(ink["cx"] - white["cx"]) > white["width"]:
            return {}
        result[side] = {
            "layer": brow["id"],
            "mesh": meshes[brow["id"]]["target"][5:],
            "ink": ink,
            "white": white,
            "lash": line,
        }
    if abs(result["left"]["white"]["cx"] - result["right"]["white"]["cx"]) < 1:
        return {}
    return result


def _actuation(row, sign, units, pivot):
    brow = row["ink"]
    eye = row["white"]
    span = brow["width"]
    orient = row["inward"]
    deg = math.degrees(math.atan(brow["slope"]))
    stretch = float(np.clip(0.93 * eye["width"] / span, 1, 1.39))
    if sign > 0:
        # The brow's inner end descends towards the nose. Leave room above
        # the upper lash even when the original brow extends past the iris.
        target = orient * 18.5
        angle = float(np.clip(target - deg, -38, 38))
        inner = 0.5 * span * stretch * math.sin(math.radians(abs(target)))
        gap = row["lash"]["top"] - brow["cy"]
        travel = float(np.clip(gap - inner - 0.22 * eye["height"], 0, 0.49 * eye["height"]))
        dx = orient * 0.04 * eye["width"]
    else:
        angle = float(np.clip(-orient * 10.0 - deg, -19, 19))
        stretch = 1.0
        travel = -0.18 * eye["height"]
        dx = -orient * 0.014 * eye["width"]
    factor, span_x, span_y = units
    operations = [
        {"type": "scale", "factors": [stretch, factor], "pivot": pivot},
        {"type": "rotate", "degrees": angle, "pivot": pivot},
        {"type": "scale", "factors": [1, 1 / factor], "pivot": pivot},
        {"type": "translate", "delta": [dx / span_x, travel / span_y]},
    ]
    return operations, {"angle": angle, "stretch": stretch, "travel_px": travel, "dx_px": dx}


async def brows(session, layers, folder, params):
    """Insert two non-simulated cages, outside all independent brow pose grids."""
    if KNIT in params:
        return {"parameter": KNIT, "existing": True}
    if folder is None or not all("ParamEye" + s + "Open" in params for s in "LR"):
        return {}
    meshes = await _base_meshes(session)
    rows = _pairs(layers, folder, meshes)
    if not rows:
        return {}
    centre = sum(r["white"]["cx"] for r in rows.values()) / 2
    for row in rows.values():
        row["inward"] = 1 if row["white"]["cx"] < centre else -1
        code = hashlib.sha256(row["layer"].encode()).hexdigest()[:10]
        await session.write(
            "swing",
            {
                "id": "BrowAct" + code,
                "name": "眉间 · " + row["layer"],
                "targets": [row["mesh"]],
                "fulcrum": "top",
                "kind": "lateral",
                "segments": 1,
                "magnitude": 0.0,
                "physics_enabled": False,
            },
            op="put",
        )
    meshes = await _base_meshes(session)
    from .rest_space import sample_rest

    canvas = await sample_rest(session, [row["mesh"] for row in rows.values()])
    seeds = []
    changes = []
    for row in rows.values():
        warp = "warp:" + meshes[row["layer"]]["parentId"]
        axes = (await session.call("workspace_inspect", {"target": warp}))[0]["axes"]
        rest = dict.fromkeys(axes, 0.0)
        anchors = await _anchors(session, warp, rest)
        v, _, _ = await topology(session, row["mesh"])
        pos = canvas[row["mesh"]]
        # Infer the pixel scale of the generated warp, whose parent can
        # have a very different aspect ratio from the painted brow.
        transform = np.linalg.lstsq(np.c_[v, np.ones(len(v))], pos, rcond=None)[0]
        units = np.linalg.norm(transform[:2], axis=1)
        spans = np.ptp(anchors, axis=(0, 1))
        if min(*spans, *units) <= 1e-5:
            raise ValueError("眉毛局部坐标退化")
        factor = float(units[1] * spans[0] / (units[0] * spans[1]))
        if not 0.04 < factor < 25:
            raise ValueError("眉部父级纵横比异常")
        origin = np.array([row["ink"]["cx"], row["ink"]["cy"]])
        pivot = np.clip((origin - transform[2]) @ np.linalg.inv(transform[:2]), 0.02, 0.98).tolist()
        row.update(warp=warp, pivot=pivot, unit_ratio=factor)
        seeds.append({"op": "seed", "target": warp, "key": {**rest, KNIT: 0}})
        for sign in [-1, 1]:
            ops, fit = _actuation(row, sign, (factor, *map(float, units)), pivot)
            row["knit" if sign > 0 else "concern"] = fit
            changes.append({"target": warp, "key": {**rest, KNIT: sign}, "operations": ops})
    await apply(
        session,
        [
            {
                "operation": "parameter_create",
                "request": {
                    "parameter_id": KNIT,
                    "name": "眉间 · 收拢",
                    "min": -1,
                    "max": 1,
                    "default": 0,
                },
            },
            {"operation": "keyform_apply", "request": {"changes": seeds}},
            {"operation": "rig_deform", "request": {"changes": changes}},
        ],
        "眉毛独立表演 · 皱眉和迟疑",
    )
    params[KNIT] = {"min": -1.0, "max": 1.0, "default": 0.0, "id": KNIT}
    return {"parameter": KNIT, "sides": rows}


def focus_values(params, *, intensity=1.0):
    """Return the angry pose in canonical parameter units and blend modes.

    Do not close an already blinking eye or hold a speaking mouth shut.
    Preserve a tracked eye aperture by multiplication, not by clamping.
    """
    p = max(0.0, min(1.0, intensity))
    dedicated = KNIT in params
    controls = {
        KNIT: (0.91 * p, "OVERWRITE"),
        "ParamMouthForm": (-0.93 * p, "OVERWRITE"),
        "ParamMouthPuckerWiden": (-0.29 * p, "OVERWRITE"),
        "ParamCheekPuff": (0.19 * p, "ADD"),
        "ParamExprBlush": (0.115 * p, "ADD"),
    }
    for side in "LR":
        controls.update(
            {
                f"ParamEye{side}Open": (1 - (0.025 if dedicated else 0.01) * p, "MULTIPLY"),
                f"ParamBrow{side}Y": ((-0.18 if dedicated else -0.56) * p, "OVERWRITE"),
                f"ParamBrow{side}Angle": ((-0.135 if dedicated else -0.48) * p, "OVERWRITE"),
                f"ParamBrow{side}Form": (-0.24 * p, "OVERWRITE"),
                f"ParamEye{side}Form": ((0.10 if dedicated else -0.12) * p, "OVERWRITE"),
            }
        )
    return {key: (round(val, 5), mode) for key, (val, mode) in controls.items() if key in params}


def anger(params):
    entries = []
    for key, (value, mode) in focus_values(params).items():
        if mode == "OVERWRITE":
            p = params[key]
            value = max(p["min"], min(p["max"], value))
        entries.append({"parameter": key, "value": value, "blend": mode})
    return {"id": "angry", "name": "生气", "fade_in": 0.225, "fade_out": 0.33, "entries": entries}


async def bind(session, layers, folder, params):
    """Install an editable, independent expression on a generated stock rig."""
    if not {"ParamEyeLOpen", "ParamEyeROpen", "ParamMouthForm"} <= params.keys():
        return {}
    report = await brows(session, layers, folder, params)
    expression = anger(params)
    await session.write("expression", {"expression": expression}, op="put")
    return {"brows": report, "angry": expression}
