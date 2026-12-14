"""Preserve the thickness of front hair at the edge of the skull.

A thin lock can curl back across itself even if its two end positions look
correct. Work in the rendered coordinates of each ArtMesh so the correction
accounts for inherited perspective, then return it to existing editable keys.
"""

from __future__ import annotations

import asyncio
import itertools
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from .flow_mesh import apply
from .mesh_fit import Trial, area, capture, changes_for, diagnose, relax
from .part_controls import _base_meshes
from .turn_space import X, Y


class _Thickness:
    """Reconcile triangle-wise minimum thickness with the shared strand vertices."""

    def __init__(self, rest, triangles):
        self.rest = rest
        self.triangles = triangles
        # A nearly collinear rest triangle cannot provide a local basis.
        self.active = triangles[abs(area(rest, triangles)) >= 0.08]
        self.ends = np.roll(self.active, -1, axis=1)
        self.edges = rest[self.active] - rest[self.ends]
        self.inv = np.linalg.inv(self._basis(rest))
        n = len(rest)
        order = np.arange(self.active.size)
        rows = np.tile(order, 2)
        cols = np.r_[self.active.ravel(), self.ends.ravel()]
        signs = np.repeat([1.0, -1.0], len(order))
        graph = coo_matrix((signs, (rows, cols)), shape=(len(order), n)).tocsr()
        self.transpose = graph.T
        # Treat the upper attachment as a strong positional constraint.
        self.depth = (rest[:, 1].max() - rest[:, 1]) / max(1, np.ptp(rest[:, 1]))
        pins = 0.16 + 48 * np.clip(1 - self.depth / 0.19, 0, 1) ** 2
        self.system = splu((graph.T @ graph + diags(pins)).tocsc())

    def _basis(self, vertices):
        return vertices[self.active[:, 1:]] - vertices[self.active[:, :1]]

    def displacement(self, posed, minimum):
        u = posed.copy()
        edges = posed[self.active] - posed[self.ends]
        for _ in range(5):
            jac = self.inv @ self._basis(u)
            left, stretch, right = np.linalg.svd(jac)
            # A reflection has one negative principal stretch, even if its
            # *absolute* area is large. Correct that direction, not the length.
            parity = np.sign(np.linalg.det(left @ right))
            left[:, :, 1] *= parity[:, None]
            stretch[:, 1] *= parity
            deficit = np.maximum(minimum - stretch, 0)
            if not deficit.any():
                break
            target = self.edges @ ((left * deficit[:, None, :]) @ right)
            target += u[self.active] - u[self.ends] - edges
            u = posed + self.system.solve(self.transpose @ target.reshape(-1, 2))
        tri = self.triangles
        signed = area(self.rest, tri)
        if (area(u, tri) * np.sign(signed) < 0.18 * np.minimum(abs(signed), 4)).any():
            u += relax(self.rest, u, tri, 0.27)
        return u - posed


def _fit(name, data, jacobian, strength=1.0):
    frames = data["xy"][name]
    triangles = data["tri"][name]
    fit = _Thickness(frames[0], triangles)
    signed = area(frames, triangles)
    ratio = np.abs(signed).sum(1) / np.abs(signed[0]).sum()
    # Thin locks suffer excessive compression over a run of angles. On
    # broader pieces it is usually just a local inversion near a corner.
    floor = strength * np.clip(0.90 - float(ratio.min()), 0.32, 0.59)
    peak = local_peak = anchor_peak = 0.0
    changes = []
    for i, (pose, vertices) in enumerate(zip(data["poses"], frames, strict=True)):
        if not any(pose.values()):
            continue
        shift = fit.displacement(vertices, floor)
        norm = np.linalg.norm(shift, axis=1)
        idx = np.flatnonzero(norm > 0.012)
        if not len(idx):
            continue
        response = jacobian[i, idx]
        if not np.isfinite(response).all() or np.max(np.linalg.cond(response)) > 2000:
            return [], {"reason": "degenerate_axis"}
        delta = np.einsum("ni,nij->nj", shift[idx], np.linalg.inv(response))
        local_peak = max(local_peak, float(np.linalg.norm(delta, axis=1).max()))
        peak = max(peak, float(norm.max()))
        anchor_peak = max(anchor_peak, float(norm[fit.depth <= 0.12].max()))
        changes.extend(changes_for(name, pose, idx, delta))
    stats = {
        "peak_px": round(peak, 4),
        "peak_local": round(local_peak, 5),
        "root_px": round(anchor_peak, 4),
        "minimum_stretch": round(float(floor), 4),
        "edits": len(changes),
    }
    extent = np.ptp(frames[0], axis=0).max()
    if peak > extent * 0.145 or local_peak > 0.255 or anchor_peak > max(0.75, 0.019 * extent):
        if strength > 0.65:
            return _fit(name, data, jacobian, 0.65)
        return [], dict(stats, reason="large_displacement")
    return changes, stats


def _weights(keys, poses):
    """Key contributions to each bilinear yaw × pitch sample. Lock the neutral."""
    mix = np.ones((len(poses), len(keys)))
    for axis in keys[0]:
        knots = sorted({k[axis] for k in keys})
        x = [p.get(axis, 0) for p in poses]
        for j, k in enumerate(keys):
            mix[:, j] *= np.interp(x, knots, [float(v == k[axis]) for v in knots])
    mix[:, 0] = 0
    return mix


def _intervals(keys, samples, name, jacobian, margin=0.23):
    """Lift a fold *between* keyforms by sharing its correction among its controls."""
    tri = samples["tri"][name]
    xy = samples["xy"][name]
    tri = tri[abs(area(xy[0], tri)) >= 0.25]
    if not len(tri):
        return []
    sign = np.sign(area(xy[0], tri))
    oriented = area(xy, tri) * sign
    if np.all(oriented > 0):
        return []
    mix = _weights(keys, samples["poses"])
    target = margin * np.minimum(abs(oriented[0]), 4.0)
    delta = np.zeros((len(keys), *xy.shape[1:]))
    depth = (xy[0, :, 1].max() - xy[0, :, 1]) / max(1, np.ptp(xy[0, :, 1]))
    freedom = 0.03 + 0.97 * np.minimum(1, depth / 0.16) ** 2
    trial = xy.copy()
    # Project the worst constraint first. Re-evaluate all incident triangles
    # in every measured pose rather than hiding an inversion one sample away.
    for _ in range(240):
        error = area(trial, tri) * sign / target
        i, j = np.unravel_index(np.argmin(error), error.shape)
        if error[i, j] > 0.78:
            break
        vertices = tri[j]
        q = trial[i, vertices]
        gradient = (q[[1, 2, 0]] - q[[2, 0, 1]])[:, ::-1] * [0.5, -0.5] * sign[j]
        change = gradient * freedom[vertices, None]
        scale = np.sum(gradient * change) * np.sum(mix[i] ** 2)
        if scale < 1.0e-7:
            break
        direction = change * (1 - error[i, j]) * target[j] / scale
        delta[:, vertices] += mix[i, :, None, None] * direction
        trial[:, vertices] = xy[:, vertices] + (
            mix @ delta[:, vertices].reshape(len(keys), -1)
        ).reshape(len(xy), 3, 2)
    moves = []
    for i, update in enumerate(delta):
        idx = np.flatnonzero(np.linalg.norm(update, axis=1) > 0.002)
        if not len(idx):
            continue
        local = np.einsum("ni,nij->nj", update[idx], np.linalg.inv(jacobian[i, idx]))
        if not np.isfinite(local).all() or np.linalg.norm(local, axis=1).max() > 0.16:
            return []
        moves.extend(changes_for(name, keys[i], idx, local))
    return moves


def _grid(xs, ys):
    zero = {X: 0.0, Y: 0.0}
    return [zero] + [{X: x, Y: y} for x in xs for y in ys if x or y]


def _samples(bounds, *, dense=False, controls=(), refine=False):
    xs, ys = bounds
    if dense:
        grid = _grid(np.linspace(xs[0], xs[-1], 55), np.linspace(ys[0], ys[-1], 21))
        # Independent, coupled controls. Exclude these from the fit.
        for x in np.linspace(xs[0], xs[-1], 19):
            for y in np.linspace(ys[0], ys[-1], 7):
                for lean, side in itertools.product((-1, 1), repeat=2):
                    grid.append(
                        {
                            X: x,
                            Y: y,
                            "ParamAngleZ": 25 * side,
                            "ParamBodyLean": 10 * lean,
                            "ParamBodyAngleX": 9 * side,
                            **dict.fromkeys(controls, side),
                        }
                    )
        return grid

    def subdivide(values, steps):
        return sorted(
            {s for a, b in itertools.pairwise(values) for s in np.linspace(a, b, steps + 1)}
        )

    if refine:
        # Include pitch midpoints as well as the two thirds. A thin triangle
        # can cross zero twice inside one gap between third samples.
        return _grid(subdivide(xs, 8), subdivide(ys, 6))
    return _grid(subdivide(xs, 4), subdivide(ys, 3))


async def _groups(session, layers):
    # Only direct, already editable hair keyforms. An inherited axis may
    # belong to the entire head; never create free-standing projections on it.
    meshes = await _base_meshes(session)
    groups = {}
    for row in layers:
        if (
            not {"hair", "front"} <= set(row.get("tags", []))
            or row.get("variant")
            or row.get("reference")
            or not row.get("visible", True)
        ):
            continue
        obj = meshes.get(row.get("id"))
        if not obj:
            continue
        detail = (await session.call("workspace_inspect", {"target": obj["target"]}))[0]
        axes = detail.get("axes", {})
        if set(axes) != {X, Y} or any(0 not in a or len(a) < 3 for a in axes.values()):
            continue
        if len(axes[X]) * len(axes[Y]) > 135:
            continue
        bounds = tuple(sorted(axes[X])), tuple(sorted(axes[Y]))
        groups.setdefault(bounds, {})[obj["target"][5:]] = [
            p for a in detail["inherited"] for p in a["parameters"] if p.startswith("ParamStudio")
        ]
    return groups


def _metrics(data, name):
    signed = area(data["xy"][name], data["tri"][name])
    bad = (signed * signed[0] < 0) & (abs(signed[0]) >= 0.5)
    return {
        "folded_poses": int(bad.any(1).sum()),
        "max_fold_px2": round(float(np.max(abs(signed[bad]), initial=0)), 4),
        "min_projected_area_ratio": round(
            float(abs(signed).sum(1).min() / max(abs(signed[0]).sum(), 0.01)), 5
        ),
    }


def _audit(before, after, name):
    if not np.array_equal(before["tri"][name], after["tri"][name]):
        raise ValueError("修正前后发束拓扑不同")
    a, b = _metrics(before, name), _metrics(after, name)
    rest = before["xy"][name][0]
    delta = np.linalg.norm(after["xy"][name] - before["xy"][name], axis=2)
    roots = rest[:, 1] >= rest[:, 1].max() - 0.12 * np.ptp(rest[:, 1])
    neutral = float(delta[0].max())
    anchor = float(delta[:, roots].max())
    span = max(float(np.ptp(rest, axis=0).max()), 1.0)
    accepted = (
        not b["folded_poses"]
        and neutral <= 0.01
        and anchor < max(1.0, span * 0.025)
        and delta.max() <= span * 0.18
        and b["min_projected_area_ratio"] >= min(0.3, 0.93 * a["min_projected_area_ratio"])
    )
    return {
        "accepted": bool(accepted),
        "before": a,
        "after": b,
        "neutral_px": round(neutral, 5),
        "root_max_px": round(anchor, 4),
        "max_px": round(float(delta.max()), 4),
    }


def _edits(changes):
    return [
        {"operation": "rig_deform", "request": {"changes": changes[i : i + 36]}}
        for i in range(0, len(changes), 36)
    ]


async def _solve(trial, original, bounds, targets):
    keys = _grid(*bounds)
    base = await asyncio.to_thread(capture, original, list(targets), poses=keys)
    poses = _samples(bounds)
    observed = await asyncio.to_thread(capture, original, list(targets), poses=poses)
    issues = diagnose(observed)
    report = {"applied": False, "poses": len(poses), "meshes": len(targets), "before": issues}
    if not issues:
        return [], report
    active = {name for name in issues if np.ptp(base["xy"][name][0], axis=0).min() > 1}
    if not active:
        return [], dict(report, reason="degenerate_mesh")
    for field in ("xy", "tri"):
        base[field] = {k: v for k, v in base[field].items() if k in active}

    def probe(shift):
        return [
            {
                "target": "mesh:" + name,
                "key": p,
                "operations": [{"type": "translate", "delta": shift}],
            }
            for name in base["xy"]
            for p in keys[1:]
        ]

    jac = await trial.derivatives(base, probe, step=0.016)
    choices, stats = {}, {}
    for name in base["xy"]:
        changes, stats[name] = _fit(name, base, jac[name])
        if changes:
            choices[name] = changes
    report["corrections"] = stats
    if not choices:
        return [], dict(report, reason="no_safe_edit")
    edits = _edits(list(itertools.chain.from_iterable(choices.values())))
    corrected = await trial.export("width", edits=edits)
    sample = await asyncio.to_thread(capture, corrected, choices, poses=poses)
    if diagnose(sample):
        poses = _samples(bounds, refine=True)
        report["refinement_poses"] = len(poses)
        sample = await asyncio.to_thread(capture, corrected, choices, poses=poses)
    # A linearized edit may itself move a vertex across a parent warp cell.
    # Measure again in Cubism after each pass, with a strict work bound.
    for iteration in range(3):
        residual = diagnose(sample)
        if not residual:
            break
        extra = []
        for name in residual:
            extra.extend(_intervals(keys, sample, name, jac[name]))
        if not extra:
            break
        report.setdefault("refinements", []).append({"residual": residual, "edits": len(extra)})
        edits += _edits(extra)
        corrected = await trial.export(f"between-{iteration}", edits=edits)
        sample = await asyncio.to_thread(capture, corrected, choices, poses=poses)
    report["after"] = diagnose(sample)
    controls = sorted({p for t in choices for p in targets[t]})
    sweep = _samples(bounds, dense=True, controls=controls)
    initial = await asyncio.to_thread(capture, original, choices, poses=sweep)
    final = await asyncio.to_thread(capture, corrected, choices, poses=sweep)
    report.update(
        axes={X: bounds[0], Y: bounds[1]},
        controls=controls,
        verification_poses=len(sweep),
        before_sha256=initial["sha256"],
        candidate_sha256=final["sha256"],
        verification={t: _audit(initial, final, t) for t in choices},
    )
    if report["after"] or not all(a["accepted"] for a in report["verification"].values()):
        return [], dict(report, reason="verification_failed")
    return edits, report


async def fit(session, layers):
    """Rehearse independent, already-keyed front strands in disposable projects."""
    from playwright.async_api import Error as PlayerError

    reports = []
    for bounds, targets in (await _groups(session, layers)).items():
        with TemporaryDirectory(prefix="strand-projection-") as tmp:
            trial = Trial(session, tmp)
            try:
                original = await trial.export("before")
                edits, report = await _solve(trial, original, bounds, targets)
            except (RuntimeError, ValueError, OSError, PlayerError, np.linalg.LinAlgError) as exc:
                reports.append({"applied": False, "reason": str(exc)[:350]})
                continue
            if edits:
                await apply(session, edits, "前发转向 · 修正过度压缩和关键形之间的翻面")
                report["applied"] = True
            reports.append(report)
    return reports


def delivery_evidence(moc, reports):
    """Repeat the independent sweep on the *packaged* meshes after native grouping."""
    issues, groups = [], []
    for group in reports:
        if not group.get("applied"):
            if group.get("before"):
                issues.append("前发原有翻面未能安全修正，请复核受影响的发束")
            elif group.get("reason"):
                issues.append("前发转向未取得原生实测结果")
            continue
        expected = group["verification"]
        axes = group["axes"]
        controls = group["controls"]
        sweep = _samples((axes[X], axes[Y]), dense=True, controls=controls)
        # Request the axes too. A lost control must not silently become a rest pose.
        delivered = capture(moc, expected, axes=[X, Y, *controls], poses=sweep)
        meshes = {name: _metrics(delivered, name) for name in expected}
        if len(sweep) != group["verification_poses"]:
            issues.append("前发转向复测范围与试算不一致")
        for name, actual in meshes.items():
            reference = expected[name]["after"]
            if actual["folded_poses"]:
                issues.append(f"交付模型前发仍有翻面 · {name}")
            if (
                abs(actual["min_projected_area_ratio"] - reference["min_projected_area_ratio"])
                > 0.005
            ):
                issues.append(f"交付模型前发投影面积与校准不一致 · {name}")
        uncovered = group.get("before", {}).keys() - meshes.keys()
        if uncovered:
            issues.append("有翻面的前发缺少复测 · " + "、".join(sorted(uncovered)))
        groups.append(
            {
                "moc_sha256": delivered["sha256"],
                "poses": len(sweep),
                "controls": controls,
                "meshes": meshes,
            }
        )
    return {
        "status": "review" if issues else ("measured" if groups else "not_required"),
        "groups": groups,
        "issues": issues,
    }
