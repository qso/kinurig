"""Recover native FK anchors from the neutral limb that will actually be drawn."""

import cv2
import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def _limb_centerline(layer, folder, neck, *, trace=False):
    rect = layer["rect"]
    with Image.open(folder / layer["image"]["path"]) as image:
        width, height = rect["width"], rect["height"]
        scale = min(1, 240 / max(width, height))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        solid = np.asarray(image.convert("RGBA").getchannel("A").resize(size)) > 125
    count, groups, stats, _ = cv2.connectedComponentsWithStats(solid.astype(np.uint8))
    if count < 2:
        return None
    solid = groups == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    yy, xx = np.nonzero(solid)
    if len(xx) < 40:
        return None
    inset = cv2.distanceTransform(np.pad(solid, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    seed = int(
        np.argmin(
            (rect["left"] + xx / scale - neck[0]) ** 2 + (rect["top"] + yy / scale - neck[1]) ** 2
        )
    )
    ids = np.full(solid.shape, -1)
    ids[yy, xx] = np.arange(len(yy))
    starts, ends, lengths = [], [], []
    for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1)):
        bx, by = xx + dx, yy + dy
        within = (bx >= 0) & (bx < size[0]) & (by >= 0) & (by < size[1])
        a = np.nonzero(within)[0]
        b = ids[by[within], bx[within]]
        valid = b >= 0
        starts.extend(a[valid])
        ends.extend(b[valid])
        lengths.extend(np.full(valid.sum(), np.hypot(dx, dy)))
    starts, ends, lengths = map(np.asarray, (starts, ends, lengths))

    def graph(weights):
        return coo_matrix((weights, (starts, ends)), shape=(len(xx), len(xx))).tocsr()

    distance = dijkstra(graph(lengths), indices=seed, directed=False)
    tip = int(distance.argmax())
    if distance[tip] < 18 or not np.isfinite(distance[tip]):
        return None
    # First find the distal fingertip along the silhouette. Then route the bones
    # through its interior so bent elbows and horizontal arms follow their own paint.
    thickness = inset[yy, xx]
    costs = lengths * (1 + 4 / (0.5 + np.minimum(thickness[starts], thickness[ends])))
    _, predecessors = dijkstra(graph(costs), indices=seed, directed=False, return_predecessors=True)
    path = [tip]
    while path[-1] != seed:
        path.append(int(predecessors[path[-1]]))
    path = np.array(path[::-1])
    line = np.column_stack((xx[path], yy[path]))
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    if trace:
        # Pixel centres and the local medial radius, in document units.
        return (line + 0.5) / scale + [rect["left"], rect["top"]], thickness[path] / scale
    anchors = []
    for position in (0.05, 0.47, 0.80, 0.985):
        x, y = (np.interp(along[-1] * position, along, line[:, axis]) for axis in (0, 1))
        anchors.append(
            [round(float(rect["left"] + x / scale), 2), round(float(rect["top"] + y / scale), 2)]
        )
    return anchors


def register_arm_bones(spec, layers, meshes, folder):
    bones = spec["bones"]
    trunk = next((b for b in bones if b["role"] == "UPPER_BODY"), None)
    head = next((b for b in bones if b["role"] == "HEAD"), None)
    if not trunk or not head:
        return {}
    result = {}
    for side, suffix, direction in (("left", "l", -1), ("right", "r", 1)):
        # A switch at its neutral/default value still supplies the original arm.
        material = [
            r
            for r in layers
            if {"arm", side} <= set(r.get("tags", []))
            and (r.get("variant") or {}).get("switch_id", 0) == 0
        ]
        if len(material) != 1 or material[0]["id"] not in meshes:
            continue
        row = material[0]
        points = _limb_centerline(row, folder, head["head"])
        if not points:
            continue
        mesh = meshes[row["id"]]["target"].removeprefix("mesh:")
        for bone in bones:
            bone["drawables"] = [d for d in bone.get("drawables", []) if d != mesh]
        parent = trunk["id"]
        for i, (role, prefix, angles) in enumerate(
            (
                ("UPPER_ARM", "arm_upper", [-90, 150]),
                ("FOREARM", "arm_fore", [-150, 150]),
                ("HAND", "hand", [-90, 90]),
            )
        ):
            bone = next((b for b in bones if b["role"] == role and b["side"] == side.upper()), None)
            if bone is None:
                bone = {
                    "id": f"{prefix}_{suffix}",
                    "name": ("左" if side == "left" else "右") + ("上臂", "前臂", "手")[i],
                    "role": role,
                    "side": side.upper(),
                    "drawables": [],
                    "direction": direction,
                    "minAngle": angles[0],
                    "maxAngle": angles[1],
                }
                bones.append(bone)
            bone.update(parent=parent, head=points[i], tail=points[i + 1])
            if i == 0:
                bone["drawables"].append(mesh)
            parent = bone["id"]
        result[side] = {"source_layer": row["id"], "mesh": mesh, "anchors_px": points}
    return result


def _joint_weights(points, widths, bone_ids):
    """Share identical bone weights at the same canvas point on both pieces.

    The forearm is the common axis for the two short blend bands. Adjacent
    rows are shared across meshes even when the two outlines sample different
    intervals. The rest of each segment is rigid under its corresponding bone.
    """
    elbow, wrist = np.asarray(points[1:3], float)
    length = np.linalg.norm(wrist - elbow)
    if length < 1:
        raise ValueError("肘腕挂点重合")
    along = (wrist - elbow) / length
    across = np.array([-along[1], along[0]])
    # Wrists have a narrower cross-section. Use a longer transition in
    # units of their own diameter to spread the bend over both drawings.
    half = np.minimum(np.asarray(widths) * np.array([1.14, 1.58]), length * 0.29)
    coords = []
    faces = []
    values = []

    def row(position, weight):
        n = len(values)
        for side in (-1, 1):
            point = elbow + position * along + side * 4.0 * length * across
            coords.extend(point.round(4).tolist())
            values.append(weight)
        if n:
            faces.extend([n - 2, n, n + 1, n - 2, n + 1, n - 1])

    row(-4 * length, {bone_ids[0]: 1.0})
    for i, center in enumerate((0.0, length)):
        for f in np.linspace(-1.0, 1.0, 7):
            # Flatten the centre so the overlap rotates almost rigidly.
            w = round(float(0.5 + 0.5 * f**3 * (2.0 - f * f)), 6)
            weights = {bone_ids[i]: round(1.0 - w, 6), bone_ids[i + 1]: w}
            row(center + f * half[i], {k: v for k, v in weights.items() if v > 0})
    row(5 * length, {bone_ids[-1]: 1.0})
    return {"positions": coords, "triangles": faces, "weights": values}


def register_cut_limbs(spec, meshes, plan, guides):
    """Override a whole-limb guess only for measured, complete sections."""
    arms = {}
    measured = plan.get("arms", {})
    lead = "right" if "right" in measured else "left"
    for side, entry in measured.items():
        records = {b["role"]: b for b in spec["bones"] if b.get("side") == side.upper()}
        chain = [records[role] for role in ("UPPER_ARM", "FOREARM", "HAND")]
        ids = [meshes[k]["target"][5:] for k in entry["layers"]]
        points = entry["anchors_px"]
        for bone in spec["bones"]:
            bone["drawables"] = [m for m in bone.get("drawables", ()) if m not in ids]
        field = _joint_weights(points, entry["joint_widths_px"], [b["id"] for b in chain])
        # Reserve a wider *forward* arc for the hand that signs the greeting.
        # A flexed elbow does not imply that the reverse bend is painted.
        # A narrower artist limit wins. The exported skin is rehearsed before use.
        reach = ((55.0, 109.0), (35.0, 39.0)) if side == lead else ((55.0, 55.0), (34.0, 34.0))
        for bone, (low, high) in zip(chain[1:], reach, strict=True):
            bone["minAngle"] = max(bone["minAngle"], -low)
            bone["maxAngle"] = min(bone["maxAngle"], high)
        for i, (bone, mesh) in enumerate(zip(chain, ids, strict=True)):
            bone.update(head=points[i], tail=points[i + 1], drawables=[*bone["drawables"], mesh])
            spec.setdefault("manualWeights", {})[mesh] = field
        arms[side] = {
            "source_layer": entry["layers"][0],
            "mesh": ids[0],
            "anchors_px": points,
            "segments": ids,
            "blend_px": entry["blend_px"],
            "source": "measured_layers",
        }
    for side, entry in plan.get("legs", {}).items():
        mesh = meshes[entry["layer"]]["target"][5:]
        guide = guides.get(mesh, {})
        joint = guide.get("knee_px")
        if not joint:
            continue
        records = {b["role"]: b for b in spec["bones"] if b.get("side") == side.upper()}
        if not {"THIGH", "SHIN"} <= records.keys():
            continue
        hip = np.array(records["THIGH"]["head"])
        ankle = np.array(records["SHIN"]["tail"])
        reach = np.linalg.norm(ankle - hip)
        if reach <= 0 or not 0.38 < np.linalg.norm(np.array(joint) - hip) / reach < 0.64:
            continue
        records["THIGH"]["tail"] = joint
        records["SHIN"]["head"] = joint
        guide["knee_registered"] = True
    return arms
