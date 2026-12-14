"""Attach authored secondary motion to classified surfaces of an editable character."""

from __future__ import annotations

import hashlib
import json
import math
import re

from .part_controls import _base_meshes
from .stance_projection import planted_stance

MATERIALS = {
    "rigid": "硬质配件",
    "flower": "胸花与结饰",
    "fitted": "贴身面料",
    "hair": "长发",
    "fringe": "短发与刘海",
    "chain": "悬挂饰品",
    "ear_wing": "耳侧羽翼",
    "fabric": "垂坠织物",
    "ruffle": "荷叶边",
    "skin": "身体",
    "paint": "五官与表情",
}


def classify(row, control):
    tags = set(row.get("tags", []))
    profile = control.get("profile")
    if "rigid" in tags or profile == "pinned":
        return "rigid"
    if "hair" in tags:
        return "hair" if "back" in tags else "fringe"
    if profile in {"ribbon", "cord"} or "pendant" in tags:
        return (
            "chain"
            if "pendant" in tags or re.search(r"tassel|chain|流苏|挂坠", row["id"], re.IGNORECASE)
            else "fabric"
        )
    if profile in {"petal", "flounce"}:
        return "ruffle"
    if "skirt" in tags:
        return "fabric"
    if profile == "fitted" and re.search(
        r"brooch|rosette|flower|boutonniere|胸花|花结", row["id"], re.IGNORECASE
    ):
        return "flower"
    if tags & {"top", "bottom"}:
        return "fitted"
    return "skin" if tags & {"neck", "arm", "leg", "foot", "face", "ear"} else "paint"


def read_materials(layers, asset_dir):
    # An agent can judge a layer from the art even when its generic ID
    # (e.g. "decoration_2") carries no information about the material.
    path = asset_dir / "motion-materials.json" if asset_dir else None
    decisions = json.loads(path.read_bytes()) if path and path.is_file() else {}
    if not isinstance(decisions, dict) or not all(
        isinstance(value, str) and value in MATERIALS for value in decisions.values()
    ):
        raise ValueError("motion-materials.json 需要从图层 ID 到材质名的映射")
    unknown = decisions.keys() - {l.get("id") for l in layers if not l.get("reference")}
    if unknown:
        raise ValueError("材质标记引用了不存在的图层 " + ", ".join(sorted(unknown)))

    return decisions


def material_plan(layers, controls, meshes, asset_dir=None):
    decisions = read_materials(layers, asset_dir)
    by_layer = {c["layer"]: c for c in controls}
    result = {}
    for layer in layers:
        lid = layer.get("id")
        if layer.get("reference") or lid not in meshes:
            continue
        control = by_layer.get(lid, {})
        material = decisions.get(lid) or classify(layer, control)
        result[meshes[lid]["target"][5:]] = {
            "layer": lid,
            "path": layer.get("group", ""),
            "name": control.get("label") or layer.get("name") or lid,
            "material": material,
            "source": "review" if lid in decisions else "semantic",
            "label": MATERIALS[material],
        }
    return result


def _inputs(spec, available):
    values = [
        {"parameter": k, "type": typ, "weight": abs(w), "reflect": w < 0}
        for k, typ, w in spec
        if k in available
    ]
    total = sum(i["weight"] for i in values)
    for item in values:
        item["weight"] = round(item["weight"] * 100 / total, 3)
    return values


def _links(lengths, mobility, delay, gravity):
    return [
        {"length": n, "mobility": mobility, "delay": delay, "acceleration": gravity}
        for n in lengths
    ]


async def _edit(session, row, config):
    await session.write(
        "modifier", {"id": row["id"], "type": row["type"], "config": config}, op="update"
    )


async def _physics(session, mesh, name, inputs, outputs, links):
    await session.write(
        "modifier",
        {
            "type": "physics",
            "targets": [{"kind": "mesh", "id": mesh}],
            "config": {
                "id": outputs[0][0].removeprefix("Param") + "Motion",
                "name": name,
                "inputs": inputs,
                "outputs": [
                    {"parameter": key, "vertex": idx, "scale": scale} for key, idx, scale in outputs
                ],
                "segments": links,
                "normalization": {
                    "position": {"min": -10.0, "default": 0.0, "max": 10.0},
                    "angle": {"min": -20.0, "default": 0.0, "max": 20.0},
                },
            },
        },
        op="add",
    )


async def _axis(session, axis, label, shapes):
    await session.write("author_axis", {"parameter": {"id": axis, "name": label}, "shapes": shapes})


def _pose(target, value, op, **kw):
    return {"target": target, "value": value, "operations": [dict(type=op, **kw)]}


async def _neck(session, layers, meshes, entries, axis):
    # The legacy neck contribution can be flattened into a sheared MOC rest
    # surface despite an upright source. Preserve the torso parent. Author
    # head follow on a clean axis with zero displacement at the default.
    necks = [l for l in layers if set(l.get("tags", [])) == {"neck"} and l.get("id") in meshes]
    if len(necks) != 1:
        return None
    layer = necks[0]
    target = meshes[layer["id"]]["target"]
    found = [
        e
        for e in entries
        if e["type"] == "face.neck"
        and e.get("effective_enabled")
        and {c["id"] for c in e["contributions"] if c["kind"] == "mesh"} == {target[5:]}
    ]
    if len(found) != 1:
        return None
    await session.write("modifier", {"id": found[0]["id"], "enabled": False}, op="enable")
    await session.write(
        "swing",
        {
            "id": "NeckFollow",
            "name": "颈部 · 锁定衣领",
            "targets": [target[5:]],
            "fulcrum": "bottom",
            "kind": "lateral",
            "segments": 1,
            "magnitude": 0.0,
            "physics_enabled": False,
        },
        op="put",
    )
    parent = (await _base_meshes(session))[layer["id"]]["parentId"]
    # Establish the independent yaw axis before skinning. Do not rotate a
    # clavicle plate. The final key grid is available only after binding.
    from .neck_follow import _shape

    shapes = [
        {"target": "warp:" + parent, "value": angle, "operations": _shape(angle, 0.28, 0.72)}
        for angle in (axis["min"], axis["max"])
        if angle
    ]
    await session.write("author_axis", {"parameter": {"id": "ParamAngleX"}, "shapes": shapes})
    return {
        "mesh": target[5:],
        "warp": "warp:" + parent,
        "layer": layer["id"],
        "replaced": found[0]["id"],
        "mode": "anchored",
    }


async def _weighted_swing(session, layers, plan, meshes, params, report):
    """Rotate a pendant in canvas units, even inside a non-square normalized cage."""
    shapes = []
    owners = []
    compensation = {"ParamBodyAngleX": [], "ParamBodyAngleY": []}
    ref = next((l["rect"] for l in layers if l.get("reference")), None)
    for layer in layers:
        obj = meshes.get(layer.get("id"), {})
        mesh = obj.get("target", "")[5:]
        if plan.get(mesh, {}).get("material") != "chain" or mesh not in report.get(
            "weighted_ends", []
        ):
            continue
        parent = obj.get("parentId", "")
        rect = layer.get("rect", {})
        aspect = rect.get("height", 0) / max(1, rect.get("width", 0))
        if not parent.startswith("Warp_Swing_") or aspect < 2:
            continue
        geom, _ = await session.call(
            "workspace_call",
            {"target": "mesh:" + mesh, "section": "vertices", "limit": 4096},
            operation="mesh_get_topology",
        )
        left, top, right, bottom = geom["bounds"]
        if right <= left or bottom <= top:
            continue
        xs = [x for _, x, y, *_ in geom["items"] if y < top + 0.06 * (bottom - top)]
        if not xs:
            continue
        pivot = [(min(xs) + max(xs)) / 2, top + 0.035 * (bottom - top)]
        # Undo anisotropic deformer coordinates, turn once around the
        # fastening and return to the local frame before interpolation.
        ratio = min(8.0, aspect * (right - left) / (bottom - top))
        # Counter the inherited length change of the torso. This mount is
        # separate from the arc (cages support at most three independent axes).
        if ref and ref["height"] > 0 and compensation.keys() <= params.keys():
            key = hashlib.sha256(mesh.encode()).hexdigest()[:10]
            await session.write(
                "swing",
                {
                    "id": "Drop" + key,
                    "name": "垂饰 · 保持长度",
                    "targets": [mesh],
                    "fulcrum": "top",
                    "kind": "lateral",
                    "segments": 1,
                    "magnitude": 0.0,
                    "physics_enabled": False,
                },
                op="put",
            )
            mount = "warp:" + (await _base_meshes(session))[layer["id"]]["parentId"]
            dx = rect["left"] + 0.5 * rect["width"] - ref["left"] - 0.5 * ref["width"]
            lateral = max(-0.022, min(0.022, 0.16 * dx / ref["height"]))
            for axis, rows in compensation.items():
                for endpoint in ("min", "max"):
                    value = params[axis][endpoint]
                    u = value / 10
                    slope = lateral if axis.endswith("X") else 0.0125
                    scale = 1 + max(-0.025, min(0.025, -slope * u + 0.0015 * abs(u)))
                    rows.append(_pose(mount, value, "scale", factors=[1.0, scale], pivot=pivot))
        # Interpolation of two rotated cages follows a chord. Compensate
        # half the cosine loss at the typical submaximal swing, capped at 2.5%.
        turn = 17.0
        arc_gain = min(1.025, 1 + 0.5 * (1 - math.cos(math.radians(turn))))
        for sign in (-1, 1):
            shapes.append(
                {
                    "target": "warp:" + parent,
                    "value": sign,
                    "operations": [
                        {"type": "scale", "factors": [1.0 / ratio, 1.0], "pivot": pivot},
                        {"type": "rotate", "degrees": sign * turn, "pivot": pivot},
                        {"type": "scale", "factors": [ratio, arc_gain], "pivot": pivot},
                    ],
                }
            )
        owners.append(mesh)
    if shapes:
        for axis, rows in compensation.items():
            if rows:
                await session.write("author_axis", {"parameter": {"id": axis}, "shapes": rows})
        key = "ParamPendantArc"
        inputs, outputs, links = pendant_arc(params)
        await _axis(session, key, "垂饰挂点旋转", shapes)
        await _physics(
            session,
            owners[0],
            "垂饰 · 挂点",
            inputs,
            outputs,
            links,
        )
        report["hanging_pivots"] = owners


def pendant_arc(params):
    # Body orientation supplies a sustained tilt. Only the quicker head movement
    # contributes translation at the pivot. A second long pendulum here would
    # double the reversal already present in the separately animated free end.
    inputs = _inputs(
        [
            ("ParamAngleX", "x", -24.5),
            ("ParamAngleY", "x", 27.5),
            ("ParamBodyAngleX", "angle", -48),
        ],
        params,
    )
    return inputs, [("ParamPendantArc", 1, 5.0)], _links([11], 0.75, 0.93, 1.35)


async def fit_joint_limits(session, limits):
    """Retarget pre-existing motion curves before narrowing joint ranges.

    The editor can persist an invalid clip when a parameter maximum shrinks.
    MOC export silently clips it, but later animation writes fail validation.
    """
    fitted = {}
    clips = (await session.call("motion", {}, op="list"))[0]["clips"]
    for row in clips:
        clip = (await session.call("motion", {"id": row["id"]}, op="get"))[0]["clip"]
        changes = {}
        for curve in clip["curves"]:
            axis = curve["parameter"]
            if axis not in limits:
                continue
            peak = max((key["value"] for key in curve["keys"]), default=0.0)
            if peak <= limits[axis]:
                continue
            gain = 0.86 * limits[axis] / peak
            for key in curve["keys"]:
                key["value"] *= gain
                for handle in ("in", "out"):
                    if key.get(handle):
                        key[handle][1] *= gain
            changes[axis] = {"before": peak, "after": peak * gain}
        if changes:
            clip.pop("builtin", None)
            await session.write("motion", {"clip": clip}, op="put")
            fitted[row["id"]] = changes
    for axis, value in limits.items():
        await session.write("parameter", {"parameter_id": axis, "max": value}, op="update")
    return fitted


def set_tip_motion(config, params):
    # The pivot handles the long swing. The free hem still needs the vertical
    # torso impulse after the middle of the cord has already settled.
    config["segments"] = _links([4, 5, 5, 6, 6], 0.79, 0.83, 0.96)
    config["inputs"] = _inputs(
        [
            ("ParamAngleX", "x", 22),
            ("ParamBodyAngleX", "x", 32),
            ("ParamBodyAngleZ", "angle", 16),
            ("ParamBodyAngleY", "x", 30),
        ],
        params,
    )
    config["outputs"][0]["scale"] = 2.25


def rear_flow(layers, asset_dir):
    """Choose long rear locks by measured length including an unsided central sheet."""
    overrides = read_materials(layers, asset_dir)
    by_id = {
        r["id"]: r
        for r in layers
        if r.get("id") and {"hair", "back"} <= set(r.get("tags", [])) and not r.get("variant")
    }
    face = next((r["rect"] for r in layers if r.get("tags") == ["face"]), None)
    path = asset_dir / "hair-flow.json" if asset_dir else None
    flow = {}
    if path and path.is_file():
        guide = json.loads(path.read_bytes())
        if guide.get("format") != "rear-locks" or guide.get("version") != 1:
            raise ValueError("无效的后发分束清单")
        flow = guide["layers"]
        if not flow.keys() <= by_id.keys():
            raise ValueError("发束清单与后发图层不匹配")
    by_id = {
        key: row for key, row in by_id.items() if overrides.get(key, classify(row, {})) == "hair"
    }
    flow = {key: item for key, item in flow.items() if key in by_id}
    if not by_id or not face or len(by_id) < 3:
        return flow
    reach = max(r["rect"]["height"] for r in by_id.values())
    if reach >= 1.8 * face["height"]:
        for key, r in by_id.items():
            if r["rect"]["height"] >= max(0.39 * reach, 1.1 * face["height"]):
                flow.setdefault(
                    key, {"role": "mantle", "length": r["rect"]["height"], "parent": key}
                )
    return flow


def _material_inputs(params):
    pitch = _inputs([("ParamAngleY", "x", 58), ("ParamBodyAngleY", "x", 42)], params)
    sway = _inputs(
        [("ParamAngleX", "x", 38), ("ParamBodyAngleX", "x", 41), ("ParamBodyAngleZ", "angle", 21)],
        params,
    )
    return pitch, sway


async def tune_generated(session, layers, meshes, plan, flow, profile, params, entries):
    """Tune generator-owned modifiers while they are still editable.

    A sleeve weld correction freezes the whole stack through skeleton.skin.
    Applying these coefficients after that operation has no effect.
    """
    report = {}
    if "ParamAngleX" in params:
        report["neck"] = await _neck(session, layers, meshes, entries, params["ParamAngleX"])
    if profile == "calm":
        return report
    pitch, sway = _material_inputs(params)
    from .scalp import attachment, soften_inherited

    # These settings must be authored before the skeleton freezes the
    # inherited chains. Short styles keep their self-contained response.
    rear = {
        r["id"]: (None, r["rect"], flow[r["id"]]["role"])
        for r in layers
        if r.get("id") in flow and r.get("visible", True)
    }
    shared = profile == "dancer" and attachment(layers, rear)["status"] == "anchored"
    for row in entries:
        if not row.get("effective_enabled"):
            continue
        if row["type"] == "hair/chains" and flow:
            cfg = row["config"]
            for slot, chain in cfg.get("physics", {}).items():
                if not slot.startswith("chain:Back:") or not any(
                    ":" + key + ":" in slot for key in flow
                ):
                    continue
                if shared and not slot.endswith(":Y") and soften_inherited(chain):
                    report.setdefault("rear_flex_slots", []).append(slot)
                    continue
                # Keep the fitted scalp warp, remove the extra vertical kick on
                # the unsided plate. All long locks share the same pitch chain.
                for output in chain.get("outputs", []):
                    output["scale"] *= 0.04 if slot.endswith(":Y") else 0.22
            await _edit(session, row, cfg)
            continue
        if row["type"] == "outfit.ribbons":
            config = row["config"]
            edits = 0
            for slot, group in config.get("physics", {}).items():
                owner = next((v for v in plan.values() if ":" + v["layer"] + ":" in slot), None)
                if not owner or owner["material"] != "chain":
                    continue
                # A weighted pendant swings from its anchor. Avoid a second
                # vertical stretch from the default ribbon chain.
                vertical = slot.endswith(":Y")
                if not (pitch if vertical else sway):
                    continue
                group["inputs"] = pitch if vertical else sway
                # The automatic chain can contain several very short links.
                # High mobility plus high acceleration on these links can
                # re-excite the secondary swing for seconds after a turn.
                for link in group.get("segments", []):
                    link["mobility"] = min(link["mobility"], 0.84)
                    link["delay"] = max(link["delay"], 0.82)
                    link["acceleration"] = min(link["acceleration"], 1.03)
                for output in group["outputs"]:
                    output["scale"] = 0.07 if vertical else 0.33
                edits += 1
            if edits:
                await _edit(session, row, config)
                report["pendulum_tracks"] = edits
            continue
    return report


async def bind_materials(
    session, layers, parts, profile, params, skeleton, *, asset_dir=None, prepared=None
):
    meshes = await _base_meshes(session)
    plan = material_plan(layers, parts, meshes, asset_dir)
    flow = rear_flow(layers, asset_dir) if profile != "calm" else {}
    report = {"surfaces": plan, "rear_flow": flow}
    entries = (await session.call("modifier", {}, op="stack"))[0]["entries"]
    if prepared is None:
        prepared = await tune_generated(
            session, layers, meshes, plan, flow, profile, params, entries
        )
    report.update(prepared)
    if stance := planted_stance(skeleton, params):
        report["stance"] = stance
        from .idle import grounded_clips

        for clip in grounded_clips(params, stance):
            if clip["id"] == "show_softbend":
                await session.write("motion", {"clip": clip}, op="put")
        report["retargeted_clips"] = await fit_joint_limits(session, stance["limits"])
        for axis, value in stance["limits"].items():
            params[axis]["max"] = value
    if profile == "calm":
        return report
    pitch, sway = _material_inputs(params)
    # Split slow leaning, inertia, and movement from a short vertical impulse.
    changed = []
    for row in entries:
        if not row.get("effective_enabled"):
            continue
        if row["type"] == "simulation" and row["config"].get("id") in {"Silk", "WeightedSilk"}:
            config = row["config"]
            if all(
                plan.get(k, {}).get("material") in {"chain", "rigid"} for k in config["targets"]
            ):
                config["inputs"] = sway
                config["exaggeration"] = 1.0
                config["material"].update(stretch=0.997, slack=0.003, damping=11.7, bend=0.74)
                await _edit(session, row, config)
                report.setdefault("weighted_ends", []).extend(config["targets"])
                report.setdefault("solver_materials", {})[config["id"]] = config["material"]
            continue
        if row["type"] != "physics":
            continue
        config = row["config"]
        key = config.get("id", "")
        # Registered fitted panels have their own direction, calibrated
        # lengths and an extra output. Only retune the older broad preset.
        if key in {"BustWaterY", "BustWaterX"} and "ParamBustSpread" in params:
            continue
        if key == "BustWaterY":
            config["inputs"] = _inputs(
                [
                    ("ParamAngleY", "x", -46),
                    ("ParamBodyAngleY", "x", -27),
                    ("ParamBodyLean", "x", 4),
                    ("ParamSkelCrouch", "x", 14),
                    ("ParamSkelHop", "x", -9),
                ],
                params,
            )
            config["segments"] = _links([6, 9], 0.84, 0.76, 1.03)
            config["outputs"][0]["scale"] = 1.55 if profile == "dancer" else 1.08
        elif key == "BustWaterX":
            config["inputs"] = _inputs(
                [
                    ("ParamAngleX", "x", -32),
                    ("ParamBodyAngleX", "x", -40),
                    ("ParamAngleZ", "angle", 14),
                    ("ParamBodyAngleZ", "angle", 14),
                ],
                params,
            )
            config["segments"] = _links([6, 10], 0.83, 0.8, 0.96)
            config["outputs"][0]["scale"] = 1.33 if profile == "dancer" else 0.95
        elif key.startswith("SilkTipLag"):
            set_tip_motion(config, params)
        elif key.startswith("HemLag"):
            config["segments"] = _links([7, 8, 9, 10], 0.81, 0.86, 0.95)
            config["outputs"][0].update(vertex=4, scale=2.1)
        else:
            continue
        if config.get("inputs"):
            await _edit(session, row, config)
            changed.append(key)
    await _weighted_swing(session, layers, plan, meshes, params, report)
    report["retuned"] = changed
    lifts = {}
    arcs = {}
    blossoms = []
    owners = {}
    for part in parts:
        mesh = part.get("mesh")
        if mesh not in plan:
            continue
        kind = plan[mesh]["material"]
        if kind not in {"hair", "flower"}:
            continue
        obj = meshes[part["layer"]]
        if not obj.get("parentId", "").startswith("Warp_Swing_"):
            continue
        warp = "warp:" + obj["parentId"]
        if kind == "hair" and pitch:
            magnitude = {"long": 0.024, "scalp": 0.012, "rear": 0.02}.get(part["profile"], 0.017)
            key = "ParamDrapeLift" if part["profile"] in ("long", "rear") else "ParamCrownLift"
            linked = flow.get(part["layer"])
            if linked:
                role = linked["role"]
                magnitude = {"mantle": 0.026, "lock": 0.029, "curl": 0.033}.get(role, 0.03)
                key = "ParamDrapeLift" if role == "mantle" else "ParamLockLift"
                axis = "ParamHairFlow" if role == "mantle" else "ParamHairEnds"
                for sign in (-1, 1):
                    arcs.setdefault(axis, []).append(
                        _pose(
                            warp,
                            sign,
                            "arc",
                            degrees=sign * (5 if role == "mantle" else 7),
                            root=[0.5, 0],
                            tip=[0.5, 1],
                            root_pin=0.32,
                        )
                    )
            owners[key] = mesh
            for sign in (-1, 1):
                lifts.setdefault(key, []).append(
                    _pose(
                        warp,
                        sign,
                        "scale",
                        factors=[1.0 - sign * magnitude * 0.28, 1.0 + sign * magnitude],
                        pivot=[0.5, 0.04],
                    )
                )
        if kind == "flower" and sway:
            for sign in (-1, 1):
                blossoms.append(_pose(warp, sign, "rotate", degrees=sign * 10, pivot=[0.5, 0.46]))
    if lifts:
        outputs = []
        for key, shapes in lifts.items():
            long = key == "ParamDrapeLift"
            if key == "ParamLockLift":
                await _axis(session, key, "卷发末梢回落", shapes)
                outputs.append((key, 4, 1.47))
                continue
            await _axis(session, key, "发梢纵向惯性" if long else "后发上段回落", shapes)
            outputs.append((key, 3 if long else 2, 1.35 if long else 0.92))
        await _physics(
            session,
            next(iter(owners.values())),
            "后发 · 上下回落",
            pitch,
            outputs,
            _links([7, 9, 11] + ([8] if "ParamLockLift" in lifts else []), 0.82, 0.84, 0.93),
        )
    if arcs and sway:
        outputs = []
        for key, shapes in arcs.items():
            ends = key == "ParamHairEnds"
            await _axis(session, key, "后发 · 发尾横摆" if ends else "后发 · 整体横摆", shapes)
            outputs.append((key, 4 if ends else 3, 1.42 if ends else 1.25))
        await _physics(
            session,
            next(iter(owners.values())),
            "后发 · 横向联动",
            sway,
            outputs,
            _links([6, 8, 10, 8], 0.77, 0.82, 1.03),
        )
    if blossoms:
        await _axis(session, "ParamBloomTurn", "胸花转动", blossoms)
        await _physics(
            session,
            next(k for k, v in plan.items() if v["material"] == "flower"),
            "胸花 · 转身惯性",
            sway,
            [("ParamBloomTurn", 2, 1.75)],
            _links([5, 8], 0.79, 0.78, 1.08),
        )
    report.update(pitch_layers=sum(map(len, lifts.values())) // 2, flower_layers=len(blossoms) // 2)
    return report
