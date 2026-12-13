"""Stabilize the blink through the full closing arc, not just at key poses.

Each painted eyelid has its own basis. Fit signed triangle altitude through
every interval for a fixed gaze and expression. Confirm the result on a
disposable native export before replaying the batch in the editor.
"""

from __future__ import annotations

import asyncio
from itertools import pairwise, product
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import minimize

from .flow_mesh import apply, topology
from .mesh_fit import Trial, area, capture, changes_for, diagnose, relative_deltas, relax
from .part_controls import _base_meshes


def _stabilize(start, frames, tri, ratio):
    """Jointly fit key displacements with a soft penalty on frame-to-frame drift."""
    n, pts, _ = frames.shape
    q = np.arange(0, n - 1 + 0.05, 0.125)
    mix = np.maximum(0, 1 - np.abs(q[:, None] - np.arange(n)))
    init = (mix @ frames.reshape(n, -1)).reshape(len(q), pts, 2)
    corners = init[:, tri]
    edges = corners - np.roll(corners, 1, axis=2)
    normal = 0.5 * np.maximum(1, np.linalg.norm(edges, axis=3).max(2))
    reference = area(start, tri)
    sign = np.sign(reference) / normal
    required = ratio * np.minimum(np.abs(reference), 2 * normal) / normal
    # Leave unaffected portions of a curve alone.
    if not np.any(area(init, tri) * np.sign(reference) < 0):
        return np.zeros_like(frames)
    active = area(frames, tri) * np.sign(reference) < 0
    delta = np.zeros_like(frames)
    for i in np.where(active.any(1))[0]:
        delta[i] = relax(start, frames[i], tri, ratio)

    def objective(values, stiffness):
        v = init + (mix @ values.reshape(n, -1)).reshape(init.shape)
        signed = area(v, tri) * sign
        residual = np.minimum(signed - required, 0)
        gradient = np.zeros_like(v)
        ids, j = np.nonzero(residual)
        if len(ids):
            g = stiffness * residual[ids, j] * sign[ids, j]
            sel = tri[j]
            points = v[ids[:, None], sel]
            opposite = points[:, [1, 2, 0]] - points[:, [2, 0, 1]]
            deriv = opposite[:, :, ::-1] * [0.5, -0.5]
            np.add.at(gradient, (ids[:, None], sel), deriv * g[:, None, None])
        anchor = values.reshape(n, pts, 2)
        score = 0.5 * (np.dot(values, values) + stiffness * np.sum(residual**2))
        grad = anchor + (mix.T @ gradient.reshape(len(q), -1)).reshape(anchor.shape)
        # Keep the motion of adjacent keys continuous.
        speed = np.diff(anchor, axis=0)
        score += 0.09 * np.sum(speed**2)
        grad[1:] += 0.18 * speed
        grad[:-1] -= 0.18 * speed
        return score, grad.ravel()

    x = delta.ravel()
    for weight in (48, 1800, 42000):
        poses = init + (mix @ x.reshape(n, -1)).reshape(init.shape)
        if np.all(area(poses, tri) * sign > 0.65 * required):
            break
        x = minimize(
            objective,
            x,
            args=(weight,),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 170, "ftol": 4e-9, "gtol": 1.0e-7},
        ).x
    return x.reshape(frames.shape)


def _pose(opening, smile, x, y):
    return {
        "ParamEyeROpen": opening,
        "ParamEyeLOpen": opening,
        "ParamEyeRSmile": smile,
        "ParamEyeLSmile": smile,
        "ParamEyeBallX": x,
        "ParamEyeBallY": y,
    }


async def _grids(session, layers, poses):
    meshes = await _base_meshes(session)
    result = {}
    checks = []
    for row in layers:
        tags = set(row.get("tags", ()))
        if (
            "eye" not in tags
            or not {"lash", "white"} & tags
            or "lower" in tags
            or row.get("variant")
            or row.get("reference")
            or not row.get("visible", True)
        ):
            continue
        obj = meshes.get(row["id"])
        if not obj:
            continue
        name = obj["target"][5:]
        axes = (await session.call("workspace_inspect", {"target": obj["target"]}))[0].get(
            "axes", {}
        )
        opening = next((p for p in ("ParamEyeLOpen", "ParamEyeROpen") if p in axes), None)
        if not opening:
            continue
        smile = opening[:-4] + "Smile"
        fields = (opening, smile, "ParamEyeBallX", "ParamEyeBallY")
        if set(axes) != set(fields) or np.prod([len(axes[k]) for k in fields]) > 320:
            continue
        # Preserve the open, relaxed drawing exactly. The regular stock rig
        # spans closed (0) through neutral (1) and often has an over-open key.
        knots = sorted(x for x in axes[opening] if 0 <= x < 0.76)
        if len(knots) < 2 or 1 not in axes[opening]:
            continue
        rest, _, _ = await topology(session, name)
        modes = []
        for mode in product(*(axes[k] for k in fields[1:])):
            ids = []
            for level in knots:
                shared = _pose(level, *mode)
                if shared not in poses:
                    poses.append(shared)
                ids.append((poses.index(shared), dict(zip(fields, (level, *mode), strict=True))))
            modes.append(ids)
            for a, b in pairwise([*knots, 1.0]):
                for alpha in (i / 8 for i in range(1, 8)):
                    sample = _pose(a + alpha * (b - a), *mode)
                    if sample not in checks:
                        checks.append(sample)
        result[name] = rest, modes, 0.148
    poses.extend(checks)
    return result


def _fit_one(rest, modes, ratio, positions, tri, mesh):
    start = positions[0]
    if len(start) != len(rest):
        return [], {"reason": "vertex_count"}
    basis = np.linalg.lstsq(np.column_stack((rest, np.ones(len(rest)))), start, rcond=None)[0]
    error = np.linalg.norm(start - rest @ basis[:2] - basis[2], axis=1).max()
    if error > 0.10 or np.linalg.cond(basis[:2]) > 100:
        return [], {"reason": "non_affine"}
    inv = np.linalg.inv(basis[:2])
    peak = local_peak = 0.0
    changes = []
    for group in modes:
        frames = positions[[i for i, _ in group]]
        delta = _stabilize(start, frames, tri, ratio)
        for (i, pose), disp in zip(group, delta, strict=True):
            if np.max(abs(disp)) < 0.004:
                continue
            peak = max(peak, float(np.max(np.linalg.norm(disp, axis=1))))
            which = np.flatnonzero(np.linalg.norm(disp, axis=1) > 0.0025)
            local = relative_deltas(positions[i] @ inv, which, disp[which] @ inv)
            if local is None:
                return [], {"reason": "collapsed_axis"}
            local_peak = max(local_peak, float(np.max(np.linalg.norm(local, axis=1))))
            changes += changes_for(mesh, pose, which, local)
    # Reject changes too large to be explained by a thin-line fold.
    stats = {"peak_px": round(peak, 4), "peak_local": round(local_peak, 5), "edits": len(changes)}
    # Broad corrections on a sharply curved lid can thicken the closed line.
    # Try a thinner positive-area target before requiring a repaint.
    if ratio > 0.125 and peak > 0.09 * np.ptp(start[:, 0]):
        return _fit_one(rest, modes, 0.125, positions, tri, mesh)
    stats["area_target"] = ratio
    if local_peak > 0.30 or peak > 0.135 * np.ptp(start[:, 0]):
        return [], dict(stats, reason="repaint_required")
    return changes, stats


async def fit(session, layers, params):
    """Check source and interpolated blinks, including extreme lateral gaze."""
    if not _pose(0, 0, 0, 0).keys() <= params.keys():
        return {}
    poses = [{}]
    grids = await _grids(session, layers, poses)
    if not grids:
        return {}
    with TemporaryDirectory(prefix="eyelid-fit-") as folder:
        trial = Trial(session, folder)
        original = await trial.export("open")
        data = await asyncio.to_thread(capture, original, list(grids), poses=poses)
        report = {
            "applied": False,
            "poses": len(poses),
            "before": diagnose(data),
            "before_sha256": data["sha256"],
            "corrections": {},
        }
        changes = []
        for name in report["before"]:
            part, stats = await asyncio.to_thread(
                _fit_one, *grids[name], data["xy"][name], data["tri"][name], name
            )
            report["corrections"][name] = stats
            changes.extend(part)
        if not changes:
            return report
        edits = [
            {"operation": "rig_deform", "request": {"changes": changes[i : i + 90]}}
            for i in range(0, len(changes), 90)
        ]
        try:
            asset = await trial.export("blink", edits=edits)
        except RuntimeError as exc:
            if "geometry_unsafe" not in str(exc):
                raise
            return dict(report, reason="geometry_unsafe")
        test = await asyncio.to_thread(capture, asset, list(grids), poses=poses)
        after = diagnose(test)
        neutral = max(
            float(np.linalg.norm(test["xy"][k][0] - data["xy"][k][0], axis=1).max()) for k in grids
        )
        report.update(after=after, after_sha256=test["sha256"], neutral_drift_px=round(neutral, 5))
        if neutral > 0.01 or any(
            key not in report["before"]
            or entry["max_fold_px2"] > max(0.04, 0.07 * report["before"][key]["max_fold_px2"])
            or entry["frames"] >= report["before"][key]["frames"]
            for key, entry in after.items()
        ):
            return dict(report, reason="rehearsal_failed")
        await apply(session, edits, "眼睑闭合 · 联合校准关键形与过渡")
        return dict(report, applied=True)
