"""Register fitted upper-arm decorations to the limb at the body yaw keys."""

import asyncio
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

from ..qa.native_solver import sample_native
from .part_controls import _base_meshes
from .psd2live_cli import Psd2LiveCli
from .psd2live_mcp import Psd2LiveMcpSession

AXIS = "ParamBodyAngleX"


def _pairs(features, parts):
    skeleton = features.get("skeleton", {})
    anchors = skeleton.get("registered_arm_anchors", {})
    clasps = skeleton.get("shoulder_clasps", {})
    result = {}
    for part in parts:
        row = clasps.get(part["layer"])
        if row and "pivot_px" in row:
            # Planar cuff and arm use the same FK rotation and yaw cage.
            continue
        if part["profile"] != "flounce" or not row or row["mesh"] != part["mesh"]:
            continue
        for side, anchor in anchors.items():
            if row["bone"] == "arm_upper_" + side[0]:
                result[part["layer"]] = (part["mesh"], anchor["mesh"])
    return result


def _measure(web, pairs, angles):
    meshes = sorted({m for pair in pairs.values() for m in pair})
    rig = sample_native(
        web,
        Path(__file__).with_name("attachment_samples.cjs"),
        args=(json.dumps({"meshes": meshes, "poses": [{AXIS: v} for v in angles]}),),
    )
    rows = [{k: np.array(v).reshape(-1, 2) for k, v in sample.items()} for sample in rig["frames"]]
    base = rows[0]
    result = {}
    for layer, (cloth, arm) in pairs.items():
        # Register against the nearest arm surface in the neutral pose, then
        # keep exactly these correspondences for both signs of the turn.
        dist, index = cKDTree(base[arm]).query(base[cloth])
        nearest = np.argsort(dist)[: max(8, len(index) // 2)]
        size = np.ptp(base[cloth], axis=0)
        if min(size) < 2 or np.median(dist[nearest]) > 0.45 * max(size):
            continue
        differences = []
        for row in rows[1:]:
            delta = (row[arm] - base[arm])[index] - (row[cloth] - base[cloth])
            differences.append(np.median(delta[nearest], axis=0).round(4).tolist())
        result[layer] = {"size": size.tolist(), "slip": differences}
    return result


async def _attach(session, pairs, changes, angles):
    shapes = []
    for layer, row in changes.items():
        mesh = pairs[layer][0]
        await session.write(
            "swing",
            {
                "id": "SleeveFit" + hashlib.sha256(layer.encode()).hexdigest()[:10],
                "name": "袖缘跟随 · " + layer,
                "targets": [mesh],
                "fulcrum": "top",
                "kind": "lateral",
                "segments": 1,
                "magnitude": 0.0,
                "physics_enabled": False,
            },
            op="put",
        )
        parent = (await _base_meshes(session))[layer]["parentId"]
        geometry, _ = await session.call(
            "workspace_call", {"target": "mesh:" + mesh, "limit": 1}, operation="mesh_get_topology"
        )
        l, t, r, b = geometry["bounds"]
        scale = np.array([r - l, b - t]) / row["size"]
        for value, delta in zip(angles, row["slip"], strict=True):
            shapes.append(
                {
                    "target": "warp:" + parent,
                    "value": value,
                    "operations": [
                        {"type": "translate", "delta": (scale * delta).round(7).tolist()}
                    ],
                }
            )
    if shapes:
        await session.write("author_axis", {"parameter": {"id": AXIS}, "shapes": shapes})


async def stabilize_sleeves(cfg, folder, info):
    features = info["rig_features"]
    pairs = _pairs(features, info["part_controls"])
    angles = features.get("parameter_ranges", {}).get(AXIS)
    if not pairs or not angles or not angles[0] < 0 < angles[1]:
        return
    web, project = folder / "probe", folder / "character.psd2live"
    before = await asyncio.to_thread(_measure, web, pairs, angles)
    report = features["sleeve_registration"] = {
        "applied": False,
        "angles": angles,
        "before": before,
    }
    changes = {k: v for k, v in before.items() if np.linalg.norm(v["slip"], axis=1).max() > 2}
    if not changes:
        return
    # A local warp can be sheared by a second, body-level transform. Measure
    # once more in canvas space and use the residual on a fresh copy of the
    # original rig. Never stack correction cages during an iteration.
    with TemporaryDirectory(prefix="cuffs-", dir=folder) as temp:
        best = None
        for attempt in range(2):
            trial = Path(temp) / str(attempt)
            trial.mkdir()
            output = trial / project.name
            async with Psd2LiveMcpSession(cfg.rigging, trial / "store") as session:
                await session.write("project", {"path": str(project.resolve())}, op="open")
                await _attach(session, pairs, changes, angles)
                await session.write("project", {"path": str(output.resolve())}, op="save_as")
            probe = trial / "probe"
            probe.mkdir()
            await asyncio.to_thread(Psd2LiveCli(cfg.rigging).export_target, output, "web", probe)
            after = await asyncio.to_thread(_measure, probe, pairs, angles)
            if not all(
                k in after
                and np.linalg.norm(after[k]["slip"]) < 0.70 * np.linalg.norm(before[k]["slip"])
                for k in changes
            ):
                break
            worst = max(np.linalg.norm(after[k]["slip"], axis=1).max() for k in changes)
            if best is not None and worst >= best[0]:
                break
            best = (worst, output, probe, after)
            if worst <= 2:
                break
            changes = {
                k: {**v, "slip": np.array(v["slip"]) + 0.9 * np.array(after[k]["slip"])}
                for k, v in changes.items()
            }
        if best is None:
            return
        _, output, probe, report["after"] = best
        output.replace(project)
        (probe / "character.p2lrt").replace(web / "character.p2lrt")
        report["applied"] = True
