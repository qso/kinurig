"""Fit residual yaw and yaw × pitch on existing native facial carriers.

All experiments run in disposable projects. Keep the fitted face surface,
gaze, eyelids, expression keyforms and attachment hierarchies intact.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..qa.eye_spacing import measure_eye_spacing
from ..qa.head_pose import measure_head_pose
from ..qa.head_turn import measure_lateral_turn
from .flow_mesh import apply
from .mesh_fit import area, capture
from .part_controls import _base_meshes
from .profiles import profile_settings
from .psd2live_cli import Psd2LiveCli
from .psd2live_mcp import Psd2LiveMcpSession
from .turn_space import LEAN, TurnSpace, X, Y, center, correction
from .yaw_depth import measure_turn


async def _carriers(session, measured):
    ids = measured["ids"]
    meshes = {v["target"].removeprefix("mesh:") for v in (await _base_meshes(session)).values()}
    brows, groups = {}, {}
    for side in ("R", "L"):
        eye = ids["eye" + side]
        brow = sorted(t for t in meshes if re.fullmatch(rf"ArtMeshEyebrow{side}\d*", t))
        if not brow:
            raise ValueError("眉毛缺失，保留原眼眶")
        brows[eye] = brow[0]
        groups[brow[0]] = brow
        groups[eye] = sorted(
            t
            for t in meshes
            if re.fullmatch(rf"ArtMesh(?:Eyewhite|Eyelash|EyeClose|Iris|Irides){side}\d*", t)
        )
        if not any(re.match(r"ArtMeshIri", t) for t in groups[eye]):
            raise ValueError("眼眶没有可核对的虹膜")
    groups[ids["nose"]] = [ids["nose"]]
    groups[ids["lips"]] = sorted(
        t for t in meshes if re.fullmatch(r"ArtMesh(?:Mouth(?:Close|Open)|Tongue|Tooth)\d*", t)
    )
    # Even if the first common warp has a unique id, it can be the parent
    # of a different family (the two-eye group or the entire face). Moving
    # that node would invalidate the simultaneous response measurement.
    face, _ = await session.call("workspace_inspect", {"target": "mesh:" + ids["face"]})
    shared_face = {a["target"] for a in face.get("inherited", ())}
    mounts, owners, axes = {}, {}, None
    for primary, family in groups.items():
        if primary not in family or not set(measured["companions"].get(primary, ())) <= set(family):
            raise ValueError("分层与编译后的眼口绘面不一致")
        shared = None
        for mesh in family:
            row, _ = await session.call("workspace_inspect", {"target": "mesh:" + mesh})
            chain = [
                a["target"]
                for a in row.get("inherited", ())
                if a["target"].startswith("warp:") and {X, Y} <= set(a.get("parameters", ()))
            ]
            for target in chain:
                owners.setdefault(target, set()).add(primary)
            shared = chain if shared is None else [t for t in shared if t in chain]
        if not shared or shared[0] in shared_face or shared[0] in mounts.values():
            raise ValueError("眼眶、眉、鼻、口没有完整的独立双轴载体")
        mounts[primary] = shared[0]
        grid = (await session.call("workspace_inspect", {"target": shared[0]}))[0]["axes"]
        if axes is not None and grid != axes:
            raise ValueError("脸部载体的头姿关键形不一致")
        axes = grid

    if any(len(owners[t]) != 1 for t in mounts.values()):
        raise ValueError("载体同时影响多组五官，保留原绑定")
    if (
        not {X, Y} <= axes.keys() <= {X, Y, LEAN}
        or not all(0 in v for v in axes.values())
        or min(max(axes[X]), -min(axes[X])) < 30
        or min(max(axes[Y]), -min(axes[Y])) < 25
        or len(axes[X]) < 5
        or len(axes[Y]) < 3
    ):
        raise ValueError("保留稀疏、非标准或另有表情轴的头部关键形")
    keys = [dict(zip(axes, v, strict=True)) for v in itertools.product(*axes.values())]
    if len(keys) > 300:
        raise ValueError("当前关键形网格超出可校准范围")
    companions = sorted(set(itertools.chain.from_iterable(groups.values())) - mounts.keys())
    return mounts, brows, keys, companions


def _checks(keys):
    """Head keys plus interpolated positions and blink/speech samples."""
    extra = [{X: x, Y: y} for x in (0, -15, 15, -30, 30) for y in (0, -25, 25)]
    for sign in (-1, 1):
        edge = min(max(sign * q[X] for q in keys), 45)
        extra += [{X: sign * x, Y: 0} for x in np.arange(5.0, edge + 0.01, 5)]
        for x in (30, edge):
            for y in (-25, 25):
                for opening in (0, 0.5, 1):
                    extra.append(
                        {
                            X: sign * x,
                            Y: y,
                            "ParamEyeLOpen": opening,
                            "ParamEyeROpen": opening,
                            "ParamEyeBallX": 0.6 * sign,
                            "ParamEyeBallY": -y / 40,
                            "ParamMouthOpenY": 0.7,
                            "ParamMouthForm": -sign * 0.6,
                        }
                    )
    return extra


def _shift(dx, dy):
    return {"type": "translate", "delta": [float(dx), float(dy)]}


def _width(fraction):
    return {"type": "scale", "factors": [1 + float(fraction), 1], "pivot": [0.5, 0.5]}


def _bounded_travel(space, responses, goals):
    """Fit common translation inside all local cages before trying a weaker pose.

    A small nose or lip carrier can run out of space before the eye corners.
    Preserve the relative feature positions by taking the same fraction of
    the common displacement on every feature, for every pitch at that yaw.
    """
    shift = (goals[space.eyes[0]] + goals[space.eyes[1]]) / 2
    shift[:, 2] = 0
    active = space.x != 0
    lower = np.zeros(len(shift))
    upper = np.ones(len(shift))
    for name, goal in goals.items():
        jac = responses[name][active]
        rhs = np.stack([goal[active] - shift[active], shift[active]], axis=-1)
        solution = np.linalg.solve(jac, rhs)
        base, step = solution[:, :2, 0], solution[:, :2, 1]
        move = abs(step) > 1e-9
        a = (-0.446 - base) / np.where(move, step, 1)
        b = (0.446 - base) / np.where(move, step, 1)
        lo = np.where(move, np.minimum(a, b), 0)
        hi = np.where(move, np.maximum(a, b), np.where(abs(base) > 0.446, -1, 1))
        np.minimum.at(upper, space.level[active], hi.min(axis=1))
        np.maximum.at(lower, space.level[active], lo.max(axis=1))
    if not np.isfinite(upper).all() or (upper < lower).any():
        return None
    factor = upper[space.level]
    for target in goals.values():
        target -= shift * (1 - factor[:, None])
    return round(float(factor.min()), 5)


def _edits(mounts, keys, responses, goals=None, operation=None):
    moves = []
    for name, warp in mounts.items():
        for i, key in enumerate(keys):
            if not key[X]:
                continue
            if operation:
                ops = [operation]
            else:
                jac = responses[name][i]
                if not np.isfinite(jac).all() or np.linalg.cond(jac) > 2000:
                    raise ValueError("无法确定局部坐标与投影的关系")
                dx, dy, dw = np.linalg.solve(jac, goals[name][i]).round(6)
                if not np.isfinite([dx, dy, dw]).all() or max(abs(dx), abs(dy)) > 0.45:
                    raise ValueError("所需位移超出独立载体的校准范围")
                ops = []
                if abs(dw) > 0.0005:
                    ops.append(_width(np.clip(dw, -0.215, 0.10)))
                if max(abs(dx), abs(dy)) > 0.0001:
                    ops.append(_shift(dx, dy))
            if ops:
                moves.append({"target": warp, "key": key, "operations": ops})
    return [
        {"operation": "rig_deform", "request": {"changes": moves[i : i + 54]}}
        for i in range(0, len(moves), 54)
    ]


def _derivative(base, measured, step):
    extent = np.ptp(base[..., 0], axis=1)
    if extent.min() < 0.25 or measured.shape != base.shape:
        raise ValueError("测量载体时绘面缺失或退化")
    return (
        np.column_stack(
            (center(measured) - center(base), np.ptp(measured[..., 0], axis=1) / extent - 1)
        )
        / step
    )


async def _export(cfg, original, dest, edits=None):
    dest.mkdir()
    project = original
    if edits:
        project = dest / original.name
        async with Psd2LiveMcpSession(cfg.rigging, dest / "store") as session:
            await session.write("project", {"path": str(original)}, op="open")
            await apply(session, edits, "眼眶、眉与鼻唇的组合头姿投影")
            await session.write("project", {"path": str(project)}, op="save_as")
    moc = dest / "model"
    moc.mkdir()
    await asyncio.to_thread(Psd2LiveCli(cfg.rigging).export_target, project, "vtube-studio", moc)
    return moc / "character.moc3"


async def _probe(cfg, project, trial, mounts, keys, baseline):
    # Distinct carriers have different scale and handedness, even for the
    # same side. Estimate the joint response of center X/Y and extent from
    # three orthogonal perturbations applied to all independent carriers.
    columns = {name: [] for name in mounts}
    for label, step, op in (
        ("dx", 0.03, _shift(0.03, 0)),
        ("dy", 0.03, _shift(0, 0.03)),
        ("width", -0.1, _width(-0.1)),
    ):
        edits = _edits(mounts, keys, None, operation=op)
        moc = await _export(cfg, project, trial / label, edits)
        obs = await asyncio.to_thread(capture, moc, mounts, poses=keys)
        for name in mounts:
            columns[name].append(
                _derivative(baseline["xy"][name][: len(keys)], obs["xy"][name], step)
            )
    return {t: np.stack(parts, axis=-1) for t, parts in columns.items()}


def _validate(before, after, ids, nkeys):
    """Check painted parts, interpolation and triangles at keys and in between."""
    for key in before["xy"]:
        if not np.array_equal(before["tri"][key], after["tri"][key]):
            raise ValueError("校准前后网格拓扑不一致")

    # Expression poses share (x,y) but are excluded from the neutral pose lookup.
    def rested(sample):
        keep = [i for i, p in enumerate(sample["poses"]) if p.keys() <= {X, Y, LEAN}]
        return TurnSpace(
            {
                "poses": [sample["poses"][i] for i in keep],
                "xy": {k: v[keep] for k, v in sample["xy"].items()},
            },
            ids,
        )

    base, result = rested(before), rested(after)
    neutral = result.x == 0
    zero = next(i for i, p in enumerate(before["poses"]) if not any(p.values()))
    drift = max(
        float(np.max(np.linalg.norm(result.xy[k][neutral] - v[neutral], axis=-1)))
        for k, v in base.xy.items()
    )
    new_folds = {}
    for key, tri in before["tri"].items():
        original = area(before["xy"][key], tri)
        current = area(after["xy"][key], tri)
        signed = original[zero]
        introduced = (
            (signed * current < 0)
            & (abs(signed) >= 0.5)
            & (abs(current) >= 0.05)
            & (signed * original >= 0)
        )
        if introduced.any():
            new_folds[key] = int(introduced.any(1).sum())
    samples = (abs(result.x) == 30) & (result.lean == 0) & (result.y == 0)
    turned = abs(result.x) >= 30
    old_ratio = float(np.mean(base.far[samples] / base.near[samples]))
    ratio = float(np.mean(result.far[samples] / result.near[samples]))
    clearance = result.cheek_room()[turned]
    minimum = np.minimum(0.07, base.cheek_room()[turned] - 0.003)
    valid = {
        "frontal_preserved": drift <= 0.12,
        "no_new_folds": not new_folds,
        "perspective_improved": ratio <= old_ratio - 0.01 and ratio >= 0.38,
        "orbits_separated": result.gap.min() > 0.55 and result.gap.max() <= 1.08,
        "eyes_readable": result.far[turned].min() > 0.32 and result.near.max() < 1.32,
        "cheek_clearance": np.all(clearance >= minimum),
        "bridge_ahead_of_lips": (result.nose[turned] > result.mouth[turned]).all(),
        "midline": (
            result.nose[turned].max() < 0.295
            and result.mouth[turned].min() > -0.02
            and result.mouth[turned].max() < 0.17
        ),
        "eye_line": abs(result.tilt).max() < 12,
    }
    for sign in (-1, 1):
        side = (result.x * sign >= 0) & (result.y == 0) & (result.lean == 0)
        order = np.flatnonzero(side)[np.argsort(abs(result.x[side]))]
        valid[f"progressive_{sign}"] = (np.diff(result.far[order]) <= 0.012).all() and (
            np.diff(result.travel[order]) >= -0.002
        ).all()
    return {
        "checks": {k: bool(v) for k, v in valid.items()},
        "neutral_delta_px": round(drift, 5),
        "minimum_cheek_room_eye_units": round(float(clearance.min()), 5),
        "new_folds": new_folds,
        "grid_poses": nkeys,
        "extra_poses": len(before["poses"]) - nkeys,
        "moc_before": before["sha256"],
        "moc_after": after["sha256"],
        "before": base.snapshot(),
        "after": result.snapshot(),
    }


async def _verify_web(cfg, candidate, work, info, profile, manifest, report):
    web = candidate / "probe"
    web.mkdir()
    await asyncio.to_thread(
        Psd2LiveCli(cfg.rigging).export_target, candidate / "character.psd2live", "web", web
    )
    shutil.copyfile(work / "probe/wallpaper_config.json", web / "wallpaper_config.json")
    features = info["rig_features"]
    head = await asyncio.to_thread(measure_head_pose, web, profile, features=features)
    eyes = await asyncio.to_thread(measure_eye_spacing, web)
    lateral = await asyncio.to_thread(
        measure_lateral_turn,
        web,
        manifest,
        candidate / "lateral-turn.png",
        yaw=min(35, profile_settings(profile).head[0]),
        ear_mounts=features.get("far_ear_mounts", []),
    )
    check = await asyncio.to_thread(measure_turn, web)
    report["web"] = {"head": head["status"], "pitch": eyes["status"], "lateral": lateral["status"]}
    if not all(v == "pass" for v in report["web"].values()) or check.get("status") != "measured":
        return None
    if (work / "poses.png").is_file():
        async with Psd2LiveMcpSession(cfg.rigging, candidate / "sheets") as session:
            await session.write(
                "project", {"path": str(candidate / "character.psd2live")}, op="open"
            )
            canvas = json.loads(manifest.read_bytes())["canvas"]
            await session.render_pose_sheets(canvas, info["items"], candidate / "poses.png")
    return head, check


async def fit_turn(cfg, folder, info, profile, manifest, stage):
    """Run once on the successful fit, after pitch, before final packaging."""
    from playwright.async_api import Error as PlayerError

    if profile not in {"dancer", "lively"}:
        return
    folder = folder.resolve()
    features = info["rig_features"]
    report = features.setdefault("yaw_projection", {"mode": "native_surface", "applied": False})
    if report.get("applied"):
        return
    try:
        before = await asyncio.to_thread(measure_turn, folder / "probe")
    except (RuntimeError, ValueError, OSError, TimeoutError, PlayerError) as error:
        report["reason"] = str(error)[:350]
        return
    sides = before.get("sides", {})
    if before.get("status") != "measured" or len(sides) != 2:
        report["reason"] = "缺少可测的独立双眼、鼻和口"
        return
    report.update(sides=sides, source_sha256=before.get("model_sha256"))
    ratios = [s["far_near_ratio"] for s in sides.values()]
    if (
        min(ratios) <= 0.58
        or max(ratios) > 1.05
        or min(s["nose_parallax"] for s in sides.values()) <= 0
    ):
        report["reason"] = "原投影已足够或转向不符合双眼投影假设"
        return
    stage("测量左右眼眶、眉毛与鼻唇的实际转头响应")
    report.pop("reason", None)
    project = folder / "character.psd2live"
    with TemporaryDirectory(dir=folder, prefix="turn-") as td:
        trial = Path(td)
        try:
            async with Psd2LiveMcpSession(cfg.rigging, trial / "inspect") as session:
                await session.write("project", {"path": str(project)}, op="open")
                mounts, brows, keys, companions = await _carriers(session, before)
            ids = before["ids"]
            targets = list(mounts) + companions + [ids["face"]]
            moc = await _export(cfg, project, trial / "source")
            poses = keys + _checks(keys)
            baseline = await asyncio.to_thread(capture, moc, targets, poses=poses)
            space = TurnSpace(
                {"xy": {k: v[: len(keys)] for k, v in baseline["xy"].items()}, "poses": keys}, ids
            )
            if min(space.far.min(), space.near.min()) < 0.3 or space.travel.min() < -0.04:
                raise ValueError("现有眼眶已高度压缩或存在反向位移")
            responses = await _probe(cfg, project, trial, mounts, keys, baseline)
            report["trials"] = []
            for gain in [1.0, 0.65] if profile == "dancer" else [0.7, 0.45]:
                stage("复核俯仰叠加侧转、眨眼、开口与中间角度")
                goals = correction(space, brows, gain)
                fraction = _bounded_travel(space, responses, goals)
                if fraction is None:
                    continue
                edits = _edits(mounts, keys, responses, goals)
                if not edits:
                    return
                candidate = trial / f"candidate-{gain}"
                moc = await _export(cfg, project, candidate, edits)
                adjusted = await asyncio.to_thread(capture, moc, targets, poses=poses)
                record = _validate(baseline, adjusted, ids, len(keys))
                report["trials"].append(dict(record, gain=gain, minimum_travel_fraction=fraction))
                if not all(record["checks"].values()):
                    continue
                verified = await _verify_web(
                    cfg, candidate, folder, info, profile, manifest, report["trials"][-1]
                )
                if verified:
                    break
            else:
                report["reason"] = "候选未通过组合头姿复核，保留原曲面"
                return
        except (
            RuntimeError,
            ValueError,
            OSError,
            TimeoutError,
            PlayerError,
            np.linalg.LinAlgError,
        ) as error:
            report["reason"] = str(error)[:350]
            return
        # No change enters the working build until both runtimes agree.
        head, measured = verified
        (candidate / project.name).replace(project)
        for path in candidate.glob("*.png"):
            path.replace(folder / path.name)
        for path in (candidate / "probe").iterdir():
            if path.is_file():
                path.replace(folder / "probe" / path.name)
        features["head_pose"] = head
        report.update(
            applied=True,
            mode="calibrated_native_surface",
            gain=gain,
            sides=measured["sides"],
            verified_sha256=measured["model_sha256"],
        )
