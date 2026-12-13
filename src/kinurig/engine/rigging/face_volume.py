"""Author occlusion from the location of each pinna and its common pendant mount."""


def _side_ear(rect, face):
    """Exclude tall fantasy ears and head-top ears from cheek occlusion."""
    depth = (rect["top"] + rect["height"] * 0.5 - face["top"]) / face["height"]
    relative_height = rect["height"] / face["height"]
    return 0.40 <= depth <= 0.83 and 0.05 <= relative_height <= 0.40


def place_ear_accessories_behind_face(layers):
    """Place side pinnae and their pendants under the cheek in original order."""
    face_index = next(
        (
            i
            for i, row in enumerate(layers)
            if row.get("tags") == ["face"] and not row.get("reference")
        ),
        None,
    )
    if face_index is None:
        return list(layers)
    behind = []
    remaining = []
    for idx, row in enumerate(layers):
        tags = set(row.get("tags", []))
        if (
            idx > face_index
            and "ear" in tags
            and not row.get("reference")
            and "front_of_face" not in tags
            and (
                "accessory" in tags
                or (not row.get("variant") and _side_ear(row["rect"], layers[face_index]["rect"]))
            )
        ):
            behind.append(row)
        else:
            remaining.append(row)
    if not behind:
        return list(layers)
    new_face_index = next(
        i
        for i, row in enumerate(remaining)
        if row.get("tags") == ["face"] and not row.get("reference")
    )
    return remaining[:new_face_index] + behind + remaining[new_face_index:]


async def tuck_far_ears(session, layers, meshes):
    face = next((row["rect"] for row in layers if set(row["tags"]) == {"face"}), None)
    if not face:
        return []
    mounts = []
    middle = face["left"] + 0.5 * face["width"]
    for row in layers:
        tags, rect = set(row.get("tags", [])), row["rect"]
        if (
            "ear" not in tags
            or "accessory" in tags
            or "front_of_face" in tags
            or row.get("variant")
            or row["id"] not in meshes
        ):
            continue
        if not _side_ear(rect, face):
            continue
        side = 1 if rect["left"] + rect["width"] / 2 >= middle else -1
        mesh = meshes[row["id"]]["target"]
        inspected, _ = await session.call("workspace_inspect", {"target": mesh})
        if not inspected.get("inherited") or inspected.get("axes"):
            continue
        mount = inspected["inherited"][0]["target"]
        if not mount.startswith("warp:") or "ParamAngleX" not in inspected["inherited"][0].get(
            "parameters", []
        ):
            continue
        warp, _ = await session.call("workspace_inspect", {"target": mount})
        yaw = sorted(v for v in warp.get("axes", {}).get("ParamAngleX", []) if side * v > 0)
        if not yaw:
            continue
        # Move the shared hanger inward in ear widths, capped by cheek size.
        travel = min(0.69, 0.145 * face["width"] / max(1, rect["width"]))
        mounts.append(
            {
                "ear": mesh,
                "mount": mount,
                "far_yaw_sign": side,
                "occlusion": "face_geometry",
                "travel": travel,
            }
        )

    # Never translate a shared whole-head or bilateral parent as a single ear.
    mounts = [m for m in mounts if sum(p["mount"] == m["mount"] for p in mounts) == 1]
    await correct_ear_channels(session, mounts)
    return mounts


async def correct_ear_channels(session, mounts, *, center_done=False):
    """Translate a common hinge on the entire yaw/pitch/lean lattice without fading."""
    from itertools import product

    neutralize = []
    for meta in mounts:
        target = meta["mount"]
        warp, _ = await session.call("workspace_inspect", {"target": target})
        axes = warp.get("axes", {})
        side = meta["far_yaw_sign"]
        yaw = [v for v in axes["ParamAngleX"] if v * side > 0]
        peak = max(map(abs, yaw))
        other = {k: v for k, v in axes.items() if k in {"ParamAngleY", "ParamBodyLean"}}
        shapes = []
        for values in product(*other.values()):
            if center_done and not any(values):
                continue
            for angle in yaw:
                fraction = (abs(angle) / peak) ** 1.42
                shapes.append(
                    {
                        "target": target,
                        "value": angle,
                        "key": dict(zip(other, values, strict=True)),
                        "operations": [
                            {
                                "type": "translate",
                                "delta": [-side * meta["travel"] * fraction, 0.010 * fraction],
                            }
                        ],
                    }
                )
        for start in range(0, len(shapes), 64):
            await session.write(
                "author_axis",
                {"parameter": {"id": "ParamAngleX"}, "shapes": shapes[start : start + 64]},
            )
        # Only the generated yaw-only opacity channel belongs to this hinge.
        # Preserve expression keys and opacity on individual drawable children.
        for channel in warp.get("channels", []):
            keys = channel.get("axes", {})
            if channel["channel"] != "opacity" or set(keys) != {"ParamAngleX"}:
                continue
            meta["solid_yaw_keys"] = keys["ParamAngleX"]
            for value in keys["ParamAngleX"]:
                neutralize.append(
                    {
                        "target": target,
                        "op": "set",
                        "key": {"ParamAngleX": value},
                        "correction_mode": "absolute",
                        "channels": {"opacity": 1.0},
                    }
                )
    if neutralize:
        await session.write("workspace_call", {"changes": neutralize}, operation="keyform_apply")


async def turn_nose_perspective(session, layers, meshes):
    """Give an independent nose mesh subtle directional foreshortening on ParamAngleX.

    A painted nose bridge looks like a sliding sticker if it only translates. Narrowing
    the receding nostril/bridge side around a pivot on the leading side turns the nose
    in 3D while preserving neutral geometry and cross-axis alignment.
    """
    nose_layer = next(
        (
            row
            for row in layers
            if row.get("tags") == ["nose"] and not row.get("variant") and row["id"] in meshes
        ),
        None,
    )
    if not nose_layer:
        return {"applied": False}
    target = meshes[nose_layer["id"]]["target"]
    inspected, _ = await session.call("workspace_inspect", {"target": target})
    carrier = next(
        (
            r["target"]
            for r in inspected.get("inherited", [])
            if r["target"].startswith("warp:") and "ParamAngleX" in r.get("parameters", [])
        ),
        None,
    )
    if not carrier:
        return {"applied": False}
    warp, _ = await session.call("workspace_inspect", {"target": carrier})
    keys = [v for v in warp.get("axes", {}).get("ParamAngleX", []) if v != 0]
    if not keys:
        return {"applied": False}
    peak = max(map(abs, keys))
    shapes = []
    for angle in keys:
        sign = 1 if angle > 0 else -1
        frac = (abs(angle) / peak) ** 1.25
        # Pivot toward the leading side of the turn so the far side foreshortens naturally.
        pivot_x = 0.72 if sign > 0 else 0.28
        shapes.append(
            {
                "target": carrier,
                "value": angle,
                "operations": [
                    {
                        "type": "scale",
                        "factors": [round(1.0 - 0.16 * frac, 4), 1.0],
                        "pivot": [pivot_x, 0.55],
                    }
                ],
            }
        )
    await session.write("author_axis", {"parameter": {"id": "ParamAngleX"}, "shapes": shapes})
    return {"applied": True, "carrier": carrier, "keys": len(shapes)}
