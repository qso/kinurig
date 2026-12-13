"""Bind a registered, independently painted arm and wrist using their own native channels."""

from .part_controls import _base_meshes


async def bind_arm_gesture(session, pack, layers, meshes):
    rows = {row.get("id"): row for row in layers}
    targets = [*pack["neutral"], pack["arm"], pack["hand"]]
    if not all(key in rows and key in meshes for key in targets):
        raise ValueError("替换手势的肩臂、手或中性组件未编译成独立网格")
    name, label = pack["id"], pack["label"]
    pose, wrist = pack["pose_parameter"], pack["wrist_parameter"]
    hand = meshes[pack["hand"]]["target"].removeprefix("mesh:")
    mount = "Gesture" + "".join(piece.capitalize() for piece in name.split("_"))
    await session.write(
        "swing",
        {
            "id": mount,
            "name": label + "手腕",
            "targets": [hand],
            "fulcrum": "bottom",
            "kind": "lateral",
            "segments": 1,
            "magnitude": 0,
            "physics_enabled": False,
        },
        op="put",
    )
    wrapped = await _base_meshes(session)
    rect = rows[pack["hand"]]["rect"]
    x, y = pack["wrist_pivot"]
    pivot = [(x - rect["left"]) / rect["width"], (y - rect["top"]) / rect["height"]]
    flip = 1 if pack["side"] == "left" else -1
    await session.write(
        "author_axis",
        {
            "parameter": {
                "id": wrist,
                "name": label + " · 腕转",
                "min": -1,
                "max": 1,
                "default": 0,
            },
            "shapes": [
                {
                    "target": "warp:" + wrapped[pack["hand"]]["parentId"],
                    "value": v,
                    "operations": [{"type": "rotate", "degrees": v * 8 * flip, "pivot": pivot}],
                }
                for v in (-1, 1)
            ],
        },
    )
    changes = []
    for key in targets:
        neutral = key in pack["neutral"]
        for value, opacity in ((0.46, int(neutral)), (0.48, 0), (0.5, int(not neutral))):
            changes.append(
                {
                    "op": "set",
                    "target": meshes[key]["target"],
                    "key": {pose: value},
                    "correction_mode": "absolute",
                    "channels": {"opacity": opacity},
                }
            )
    await session.write("workspace_call", {"changes": changes}, operation="keyform_apply")
    await session.write(
        "expression",
        {
            "expression": {
                "id": name,
                "name": label,
                "fade_in": 0.15,
                "fade_out": 0.16,
                "entries": [{"parameter": pose, "blend": "OVERWRITE", "value": 1}],
            }
        },
        op="put",
    )

    def curve(axis, points):
        return {"parameter": axis, "keys": [{"time": t, "value": v} for t, v in points]}

    motion = name + "_gesture"
    await session.write(
        "motion",
        {
            "clip": {
                "id": motion,
                "name": label + " · 邀舞",
                "duration": 2.8,
                "loop": False,
                "fps": 60,
                "fade_in": 0.035,
                "fade_out": 0.04,
                "curves": [
                    curve(pose, [(0, 0), (0.10, 0), (0.23, 1), (2.5, 1), (2.67, 0), (2.8, 0)]),
                    curve(
                        wrist,
                        [
                            (0, 0),
                            (0.23, -0.44),
                            (0.53, -0.22),
                            (0.85, 0.72),
                            (1.12, 0.84),
                            (1.4, 0.58),
                            (1.7, 0.30),
                            (1.98, 0.53),
                            (2.25, 0.28),
                            (2.52, -0.15),
                            (2.8, 0),
                        ],
                    ),
                ],
            }
        },
        op="put",
    )
    return {
        "kind": "arm_gesture",
        "id": name,
        "label": label,
        "side": pack["side"],
        "key": "H" if pack["side"] == "left" else "J",
        "motion_label": label + " · 邀舞",
        "pose": pose,
        "wrist": wrist,
        "motion": motion,
        "expression": name,
        "neutral_meshes": [meshes[k]["target"].removeprefix("mesh:") for k in pack["neutral"]],
        "arm_mesh": meshes[pack["arm"]]["target"].removeprefix("mesh:"),
        "hand_mesh": hand,
    }
