"""Author interchangeable hand artwork and hinged folding-fan ribs on native model channels."""

import json
import math

from .part_controls import _base_meshes


def _track(id_, samples):
    return {"parameter": id_, "keys": [{"time": time, "value": value} for time, value in samples]}


def validate_pose_materials(folder, layers):
    packet = folder / "pose-packs.json"
    if not packet.is_file():
        return
    identifiers = {r.get("id") for r in layers}
    for name, pack in json.loads(packet.read_bytes()).get("packs", {}).items():
        required = {
            pack["arm"],
            pack["hand"],
            *pack["neutral"],
            *pack.get("foreground_arm", []),
            *(b["layer"] for b in pack.get("blades", [])),
            *(g["layer"] for g in pack.get("glints", [])),
        }
        if missing := required - identifiers:
            raise ValueError(f"姿势 {name} 缺少 Layout 图层 {', '.join(sorted(missing))}")


async def _fold_rib(session, mesh, mount, rect, hinge, degrees, heading):
    # The added mount has a margin, and its parent's two coordinate axes use different
    # units. Read the actual compiled cage before rotating a rigid rib in canvas pixels.
    mesh_info, _ = await session.call(
        "workspace_call", {"target": mesh, "limit": 1}, operation="mesh_get_topology"
    )
    cage, _ = await session.call(
        "workspace_call", {"target": mount, "detail": "points"}, operation="warp_get_controls"
    )
    x0, y0, x1, y1 = mesh_info["bounds"]
    anchors = [point for point in cage["controls"] if point["kind"] == "anchor"]
    if not anchors:
        raise ValueError(f"扇骨 {mesh} 缺少可测的控制笼")
    dx, dy = (max(p[a] for p in anchors) - min(p[a] for p in anchors) for a in ("x", "y"))
    if min(dx, dy, x1 - x0, y1 - y0) <= 1e-9:
        raise ValueError(f"扇骨 {mesh} 的控制笼或画面范围为空")
    cx = x0 + (hinge[0] - rect["left"]) / rect["width"] * (x1 - x0)
    cy = y0 + (hinge[1] - rect["top"]) / rect["height"] * (y1 - y0)
    pixel_x = rect["width"] / ((x1 - x0) * dx)
    pixel_y = rect["height"] / ((y1 - y0) * dy)
    ratio = pixel_y / pixel_x
    pivot = [cx, cy]
    return {
        "target": mount,
        "value": 0,
        "operations": [
            {"type": "scale", "factors": [1, ratio], "pivot": pivot},
            # The silk concertina also pleats along the stack of guards. Keeping each
            # sector fully spread would leave a broad triangular fan at zero opening.
            {"type": "rotate", "degrees": degrees - heading, "pivot": pivot},
            {"type": "scale", "factors": [0.42, 1], "pivot": pivot},
            {"type": "rotate", "degrees": heading, "pivot": pivot},
            {"type": "scale", "factors": [1, 1 / ratio], "pivot": pivot},
        ],
    }


async def bind_pose_packs(session, folder, layers):
    packet = folder / "pose-packs.json"
    if not packet.is_file():
        return {}
    entries = json.loads(packet.read_bytes())["packs"]
    meshes = await _base_meshes(session)
    by_id = {layer["id"]: layer for layer in layers}
    features = {}
    for name, pack in entries.items():
        if pack.get("kind") == "arm_gesture":
            from .arm_gestures import bind_arm_gesture

            features[name] = await bind_arm_gesture(session, pack, layers, meshes)
            continue
        if name != "hand_fan":
            raise ValueError(f"缺少姿势绑定器 {name}")
        pose, opening = pack["pose_parameter"], pack["opening_parameter"]
        shapes = []
        targets = [
            *pack["neutral"],
            pack["arm"],
            *pack.get("foreground_arm", []),
            pack["hand"],
            *(blade["layer"] for blade in pack["blades"]),
        ]
        glints = pack.get("glints", [])
        reflected = {g["blade"]: g["layer"] for g in glints}
        for layer_id in [*targets, *reflected.values()]:
            if layer_id not in meshes:
                raise ValueError(f"姿势替换件没有编译成独立网格 {layer_id}")
        # Each separately painted silk pleat gets its own local mount below the body.
        # Authoring on the compiled clothing mesh itself is overridden by its parent.
        for index, blade in enumerate(pack["blades"], 1):
            layers_on_rib = [blade["layer"]]
            if blade["layer"] in reflected:
                layers_on_rib.append(reflected[blade["layer"]])
            await session.write(
                "swing",
                {
                    "id": f"FanRib{index:02d}",
                    "name": f"折扇骨 {index:02d}",
                    "targets": [
                        meshes[key]["target"].removeprefix("mesh:") for key in layers_on_rib
                    ],
                    "fulcrum": "bottom",
                    "kind": "lateral",
                    "segments": 1,
                    "magnitude": 0,
                    "physics_enabled": False,
                },
                op="put",
            )
        wrapped = await _base_meshes(session)
        middle_leaf = pack["blades"][len(pack["blades"]) // 2]["layer"]
        mid = by_id[middle_leaf]["rect"]
        heading = math.degrees(
            math.atan2(
                mid["left"] + mid["width"] / 2 - pack["hinge"][0],
                pack["hinge"][1] - mid["top"] - mid["height"] / 2,
            )
        )
        for blade in pack["blades"]:
            key = blade["layer"]
            shapes.append(
                await _fold_rib(
                    session,
                    meshes[key]["target"],
                    "warp:" + wrapped[key]["parentId"],
                    by_id[key]["rect"],
                    pack["hinge"],
                    blade["closed_rotation"],
                    heading,
                )
            )
        await session.write(
            "author_axis",
            {
                "parameter": {"id": opening, "name": "折扇开度", "min": 0, "max": 1, "default": 1},
                "shapes": shapes,
            },
        )
        # The standard switch scaffolds both alternatives at full opacity at its midpoint.
        # Move both sides of that same switch together during manual drags and motion fades.
        changes = []
        for key in targets:
            alternate = key not in pack["neutral"]
            for value, rest_alpha, posed_alpha in [(0.46, 1, 0), (0.48, 0, 0), (0.5, 0, 1)]:
                changes.append(
                    {
                        "target": meshes[key]["target"],
                        "op": "set",
                        "key": {pose: value},
                        "correction_mode": "absolute",
                        "channels": {"opacity": posed_alpha if alternate else rest_alpha},
                    }
                )
        await session.write("workspace_call", {"changes": changes}, operation="keyform_apply")
        gleam = "ParamFanGleam"
        if glints:
            await session.write(
                "parameter",
                {"parameter_id": gleam, "name": "金绘扫光", "min": 0, "max": 1, "default": 0},
                op="create",
            )
            steps = len(glints) + 1
            for i, glint in enumerate(glints, 1):
                center = i / steps
                phases = sorted({0, max(0, (i - 1) / steps), center, min(1, (i + 1) / steps), 1})
                keys = [
                    {
                        "target": meshes[glint["layer"]]["target"],
                        "op": "set",
                        "key": {pose: held, opening: open_value, gleam: phase},
                        "correction_mode": "absolute",
                        "channels": {
                            "opacity": float(held == 1 and open_value == 1 and phase == center)
                        },
                    }
                    for held in (0, 0.5, 0.95, 1)
                    for open_value in (0, 0.94, 1)
                    for phase in phases
                ]
                await session.write("workspace_call", {"changes": keys}, operation="keyform_apply")
        await session.write(
            "expression",
            {
                "expression": {
                    "id": "hand_fan",
                    "name": "执扇",
                    "fade_in": 0.16,
                    "fade_out": 0.16,
                    "entries": [{"parameter": pose, "blend": "OVERWRITE", "value": 1}],
                }
            },
            op="put",
        )
        # The fan arrives folded. Spread the painted silk on its actual brass pivot, allow
        # an overshoot/settle, then fold, withdraw the wrist and return to neutral.
        clip = {
            "id": "fan_flourish",
            "name": "展扇",
            "duration": 3.4,
            "loop": False,
            "fade_in": 0.04,
            "fade_out": 0.04,
            "fps": 60,
            "curves": [
                _track(pose, [(0, 0), (0.12, 0), (0.24, 1), (3.12, 1), (3.32, 0), (3.4, 0)]),
                _track(
                    opening,
                    [
                        (0, 0),
                        (0.34, 0),
                        (0.48, 0.13),
                        (0.70, 0.76),
                        (0.82, 1),
                        (1.04, 0.94),
                        (1.17, 1),
                        (2.28, 1),
                        (2.55, 0.86),
                        (2.93, 0.06),
                        (3.16, 0.03),
                        (3.31, 0),
                        (3.4, 1),
                    ],
                ),
            ],
        }
        if glints:
            clip["curves"].append(
                _track(gleam, [(0, 0), (1.20, 0), (1.78, 1), (2.80, 1), (2.96, 0), (3.4, 0)])
            )
        await session.write("motion", {"clip": clip}, op="put")
        features[name] = {
            "hinge": pack["hinge"],
            "label": "执扇",
            "side": "right",
            "key": "F",
            "motion_key": "G",
            "pose": pose,
            "opening": opening,
            "expression": "hand_fan",
            "motion": "fan_flourish",
            "neutral_meshes": [meshes[k]["target"][5:] for k in pack["neutral"]],
            "arm_mesh": meshes[pack["arm"]]["target"][5:],
            "foreground_arm_meshes": [
                meshes[key]["target"][5:] for key in pack.get("foreground_arm", [])
            ],
            "hand_mesh": meshes[pack["hand"]]["target"][5:],
            "blade_meshes": [meshes[b["layer"]]["target"][5:] for b in pack["blades"]],
        }
        if glints:
            features[name].update(
                glint_parameter=gleam,
                glint_meshes=[meshes[g["layer"]]["target"][5:] for g in glints],
            )
    return features


def assign_pose_shortcuts(folder, settings, pose_packs=None):
    """Keep author keys and assign available gestures by their actual exported parameters."""
    model_path = folder / "character.model3.json"
    if not model_path.is_file():
        return
    hotkeys = settings.get("Hotkeys", [])
    used = {k for hot in hotkeys for k in (hot.get("Triggers") or {}).values() if k}
    expression_keys = {"ParamPoseHandFan": "F", "ParamPoseBeckon": "H"}
    for pack in (pose_packs or {}).values():
        if pack.get("pose") and pack.get("key"):
            expression_keys[pack["pose"]] = pack["key"]
    for hot in hotkeys:
        file = hot.get("File", "")
        action = hot.get("Action")
        triggers = hot.get("Triggers") or {}
        if (
            action not in {"ToggleExpression", "TriggerAnimation"}
            or triggers.get("Trigger1")
            or not file
            or not (folder / file).is_file()
        ):
            continue
        data = json.loads((folder / file).read_bytes())
        if action == "ToggleExpression":
            ids = {p.get("Id") for p in data.get("Parameters", [])}
            key = next((key for axis, key in expression_keys.items() if axis in ids), None)
            if not key:
                continue
        elif action == "TriggerAnimation" and {c.get("Id") for c in data.get("Curves", [])} >= {
            "ParamPoseHandFan",
            "ParamFanOpen",
        }:
            key = "G"
        else:
            continue
        if key not in used:
            triggers["Trigger1"] = key
            hot["Triggers"] = triggers
            used.add(key)
