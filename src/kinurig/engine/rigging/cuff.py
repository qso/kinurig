"""Register a gathering band and its fan of separate folds at one physical fastener."""

from __future__ import annotations

import numpy as np

from .flow_mesh import apply, topology
from .sleeve_clasps import is_shoulder_drape


def assembly(layers):
    """Look up a marked pin on the same sleeve. Long shoulder veils stay under silk physics."""
    result = {}
    for side in ("right", "left"):
        pieces = [
            r
            for r in layers
            if is_shoulder_drape(r) and side in r.get("tags", []) and not r.get("variant")
        ]
        mounts = []
        for r in pieces:
            if "Pin" in r["group"].split("/"):
                box = r["rect"]
                p = np.array((box["left"] + box["width"] / 2, box["top"] + box["height"] / 2))
                mounts.append((r["id"], p, max(box["width"], box["height"])))
        for r in pieces:
            if not mounts:
                continue
            box = r["rect"]
            if box["height"] > 1.85 * box["width"]:
                continue
            corner = np.array([box["left"], box["top"]])
            size = np.array([box["width"], box["height"]])
            hits = [
                (pin, p, w)
                for pin, p, w in mounts
                if np.linalg.norm(p - np.clip(p, corner, corner + size)) <= w * 0.18
            ]
            if len(hits) != 1:
                continue
            pin, p, w = hits[0]
            result[r["id"]] = {"pin": pin, "pivot_px": p.tolist(), "width": w, "side": side}
    return result


async def bind_cuffs(session, layers, parts, meshes, *, sides):
    group = {k: v for k, v in assembly(layers).items() if v["side"] in sides}
    if not group:
        return
    from .rest_space import sample_rest

    rest = await sample_rest(session, [meshes[k]["target"][5:] for k in group])
    edits = []
    for part in parts:
        key = part["layer"]
        if key not in group:
            continue
        mesh = meshes[key]["target"].removeprefix("mesh:")
        target = "mesh:" + mesh
        info = group[key]
        points = rest[mesh]
        v, _t, _e = await topology(session, mesh)
        if len(v) != len(points):
            raise ValueError(f"{mesh} 袖扣网格与挂点不一致")
        pivot = np.asarray(info["pivot_px"])
        offset = points - pivot
        size = np.ptp(points, axis=0)
        active = part["profile"] == "flounce"
        radians = np.deg2rad(8.5 if active else 4.5)
        v = (v - v.min(0)) / np.ptp(v, axis=0)
        shapes = []
        for sign in (-1, 1):
            a = sign * radians
            rot = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            delta = offset @ rot - offset
            ops = []
            for start in range(0, len(v), 16):
                ids = list(range(start, min(start + 16, len(v))))
                ops.append(
                    {
                        "type": "landmarks",
                        "selection": {"indices": ids},
                        "from": v[ids].tolist(),
                        "to": (v[ids] + delta[ids] / size).tolist(),
                    }
                )
            shapes.append({"target": target, "key": {part["parameter"]: sign}, "operations": ops})
        edits.append(
            {
                "operation": "parameter_create",
                "request": {
                    "parameter_id": part["parameter"],
                    "name": part["label"],
                    "min": -1,
                    "max": 1,
                    "default": 0,
                },
            }
        )
        edits.append(
            {
                "operation": "keyform_apply",
                "request": {
                    "changes": [{"op": "seed", "target": target, "key": {part["parameter"]: 0}}]
                },
            }
        )
        edits.append({"operation": "rig_deform", "request": {"changes": shapes}})
        part["clasp"] = {**info, "max_excursion_fraction": 0.35}
    await apply(session, edits, "袖褶围绕袖扣的物理挂点转动")


async def separate_fabric(session, skeleton, mounts, checkpoint=None):
    """Remove accidental cloth-to-skin Glue from the compiled skeleton.

    Skinning automatically welds drawings crossing the elbow. Cloth wraps
    around this joint but is not continuous with the forearm underneath.
    Keep all the actual skin-to-skin welds, and keep an editable pre-bake
    checkpoint. Baking before adding physics preserves live simulations.
    """
    from .part_controls import _base_meshes

    arms = skeleton.get("registered_arm_anchors", {})
    rest = skeleton.get("shoulder_clasps", {})
    candidates = []
    sides = {
        b["id"]: b["side"].lower()
        for b in skeleton.get("bones", ())
        if b["role"] == "UPPER_ARM" and b.get("side")
    }
    for layer, attachment in rest.items():
        # Free sleeve panels have a shoulder bone but no decorative pin.
        # A cuff decoration is optional. It must not decide whether fur,
        # flounces and veils are welded to the elbow.
        side = mounts.get(layer, {}).get("side") or sides.get(attachment["bone"])
        pieces = arms.get(side, {}).get("segments", [])
        if len(pieces) != 3:
            continue
        candidates.append((layer, attachment["mesh"], pieces[1]))
    if not any(len(arm.get("segments", [])) == 3 for arm in arms.values()):
        return
    stack = (await session.call("modifier", {}, op="stack"))[0]["entries"]
    # A deferred local warp (e.g. neck follow) may be sorted after skinning.
    # Freeze exactly the skin prefix and leave those later controls live.
    skin = [e for e in stack if e["type"] == "skeleton.skin" and e.get("effective_enabled")]
    if len(skin) != 1 or any(
        e["type"] == "simulation" and e.get("effective_enabled") for e in stack
    ):
        raise ValueError("需要在骨架定型后、添加布料模拟前核对袖口连接")
    if checkpoint:
        await session.write("project", {"path": str(checkpoint.resolve())}, op="save_as")
    await session.write("modifier", {"id": skin[0]["id"], "scope": "prefix"}, op="apply")
    skeleton["skin_applied"] = True
    current = await _base_meshes(session)
    for layer, sleeve, forearm in candidates:
        if current[layer]["target"] != "mesh:" + sleeve:
            raise ValueError(f"{layer} 骨架应用后网格 ID 变化")
        a, _, _ = await topology(session, sleeve)
        b, _, _ = await topology(session, forearm)
        try:
            await session.write(
                "workspace_call",
                {
                    "action": "unglue",
                    "mesh_a": sleeve,
                    "mesh_b": forearm,
                    "hits_a": list(range(len(a))),
                    "hits_b": list(range(len(b))),
                },
                operation="canvas_glue_edit",
            )
            rest[layer]["released_from"] = forearm
        except RuntimeError as exc:
            if "No glue between these meshes" not in str(exc):
                raise
            rest[layer]["already_separate"] = True
