"""Keep a hanging shoulder drape attached to its clasp during FK."""

import hashlib

import numpy as np

from .flow_mesh import topology
from .rest_space import sample_rest


def is_shoulder_drape(layer):
    return "ShoulderSilk" in (layer.get("group") or "").split("/")


def weight_shoulder_drapes(skeleton, layers, meshes, canvas=None):
    drapes = [row for row in layers if is_shoulder_drape(row)]
    if not drapes:
        return {}
    rects = [row["rect"] for row in layers if row.get("rect")]
    left = min([0] + [r["left"] for r in rects])
    top = min([0] + [r["top"] for r in rects])
    right = max([(canvas or {}).get("width", 0)] + [r["left"] + r["width"] for r in rects])
    bottom = max([(canvas or {}).get("height", 0)] + [r["top"] + r["height"] for r in rects])
    if right <= left or bottom <= top:
        raise ValueError("肩部披帛缺少有效画布范围")
    registered = {}
    for row in drapes:
        side = next((s for s in ("left", "right") if s in row.get("tags", ())), None)
        if not side or row["id"] not in meshes:
            continue
        upper = next(
            (
                b
                for b in skeleton["bones"]
                if b["role"] == "UPPER_ARM" and b["side"] == side.upper()
            ),
            None,
        )
        if upper is None:
            continue
        mesh = meshes[row["id"]]["target"].removeprefix("mesh:")
        for bone in skeleton["bones"]:
            bone["drawables"] = [d for d in bone.get("drawables", ()) if d != mesh]
        upper["drawables"].append(mesh)
        # A constant weight field covers even transparent gaps and future remeshes.
        # Automatic proximity weighting mistakes the hanging end for forearm or
        # hand tissue, adding a two-way native Glue across the overlapping paint.
        skeleton.setdefault("manualWeights", {})[mesh] = {
            "positions": [left, top, right, top, right, bottom, left, bottom],
            "triangles": [0, 1, 2, 0, 2, 3],
            "weights": [{upper["id"]: 1.0} for _ in range(4)],
        }
        registered[row["id"]] = {"mesh": mesh, "bone": upper["id"]}
    return registered


def hanging_frame(vertices, canvas):
    """Identify the local lattice edge facing up on the rendered canvas.

    A fully weighted panel may be in the *bone's* frame. Its material
    coordinates can run from hem to shoulder, even for the same source art.
    Keep the arc on the dominant lattice direction so it pins a whole row.
    """
    if len(vertices) != len(canvas) or len(vertices) < 3:
        raise ValueError("袖片顶点与编译后的顶点不一致")
    lo = vertices.min(axis=0)
    span = np.ptp(vertices, axis=0)
    if min(span) <= 0:
        raise ValueError("袖片控制网格范围为空")
    uv = (vertices - lo) / span
    design = np.column_stack((uv, np.ones(len(uv))))
    matrix, _, rank, _ = np.linalg.lstsq(design, canvas, rcond=None)
    if rank != 3 or not np.isfinite(matrix).all():
        raise ValueError("袖片无法确定画布朝向")
    down = matrix[:2, 1]
    axis = int(np.argmax(np.abs(down)))
    if abs(down[axis]) < 1e-4:
        raise ValueError("袖片没有可用的纵向跨度")
    reverse = down[axis] < 0
    root = lo + span / 2
    tip = root.copy()
    root[axis] = lo[axis] + (span[axis] if reverse else 0)
    tip[axis] = lo[axis] + (0 if reverse else span[axis])
    return {
        "fulcrum": (("left", "right"), ("top", "bottom"))[axis][int(reverse)],
        "root": root.tolist(),
        "tip": tip.tolist(),
        "handedness": -1 if np.linalg.det(matrix[:2]) < 0 else 1,
        "canvas_error_px": round(
            float(np.max(np.linalg.norm(design @ matrix - canvas, axis=1))), 4
        ),
    }


async def hanging_frames(session, meshes, names):
    """One external neutral export per batch, paired by native vertex index."""
    ids = {k: meshes[k]["target"].removeprefix("mesh:") for k in names}
    reference = await sample_rest(session, list(ids.values()))
    result = {}
    for key, mesh in ids.items():
        v, _, _ = await topology(session, mesh)
        result[key] = hanging_frame(v, reference[mesh])
    return result


async def author_drape_swing(session, mount, parameter, label, frame, *, replace=False):
    """Pin the upper silk and bend its free end inside the actual local cage."""
    if replace:
        # A pre-existing manual curve is in the cage's old, automatically
        # skinned coordinate system. This mount belongs exclusively to one drape.
        await session.write(
            "workspace_call",
            {"changes": [{"op": "reset", "target": mount, "all_keys": True, "to": "default"}]},
            operation="keyform_apply",
        )
    await session.write(
        "author_axis",
        {
            "parameter": {"id": parameter, "name": label},
            "shapes": [
                {
                    "target": mount,
                    "value": sign,
                    "operations": [
                        {
                            "type": "arc",
                            "degrees": sign * 8 * frame["handedness"],
                            "root": frame["root"],
                            "tip": frame["tip"],
                            "root_pin": 0.24,
                        }
                    ],
                }
                for sign in (-1, 1)
            ],
        },
    )


async def bind_drape_swings(session, layers, parts, meshes, *, replace=False):
    drapes = {row["id"] for row in layers if is_shoulder_drape(row)}
    loose = [p for p in parts if p["layer"] in drapes and not p.get("clasp", {}).get("pivot_px")]
    frames = await hanging_frames(session, meshes, [p["layer"] for p in loose])
    for part in loose:
        key = part["layer"]
        mesh = meshes[key]
        # A later sleeve registration may have inserted its own yaw cage.
        # Only the user trim warp is disposable on an alpha repaint.
        mount = "warp:" + mesh["parentId"]
        if replace:
            info = (await session.call("workspace_inspect", {"target": mesh["target"]}))[0]
            tag = "warp:Warp_Swing_modifier:P" + hashlib.sha256(key.encode()).hexdigest()[:10] + ":"
            matches = [
                r["target"]
                for r in info["inherited"]
                if r["target"].startswith(tag) and part["parameter"] in r.get("parameters", [])
            ]
            if len(matches) != 1:
                raise ValueError(f"{key} 没有独立的肩部调节网格")
            mount = matches[0]
        await author_drape_swing(
            session,
            mount,
            part["parameter"],
            part["label"],
            frames[key],
            replace=replace,
        )
        part["clasp"] = {
            "pinned_top_fraction": 0.05,
            "max_excursion_fraction": 0.35,
            "local_frame": frames[key],
        }
