"""Condition the elbow and wrist across their actual FK key grids after skinning."""

import asyncio
import copy
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.distance import cdist

from .mesh_fit import Trial, area, capture, changes_for, diagnose, edit, relax


class JointRangeError(ValueError):
    """This joint grid cannot be used without changing the drawing or arc."""


def gesture_side(skeleton, params):
    arms = skeleton.get("registered_arm_anchors", {})
    for label, name in (("R", "right"), ("L", "left")):
        if "ParamArm" + label + "A" in params and len(arms.get(name, {}).get("segments", ())) == 3:
            return name
    return "right" if "ParamArmRA" in params else "left"


async def fit_gesture_range(session, skeleton, mounts, checkpoint):
    """Fit the greeting, backing off from folds using a pristine pre-skin rig.

    Never bypass the editor safety check. Only retry diagnosed joint geometry
    failures. Every smaller grid is baked and sampled again in the native SDK.
    """
    from .cuff import separate_fabric

    ranges = []
    initial = copy.deepcopy(skeleton)
    for elbow, wrist in ((109.0, 39.0), (87.0, 36.0), (55.0, 34.0)):
        if ranges:
            await session.write("project", {"path": str(checkpoint.resolve())}, op="open")
            spec = (await session.call("skeleton", {}, op="get"))[0]["spec"]
            skeleton.clear()
            skeleton.update(copy.deepcopy(initial))
            by_id = {b["id"]: b for b in skeleton["bones"]}
            for bone in spec["bones"]:
                role = bone["role"]
                if role not in ("FOREARM", "HAND") or bone["id"] not in by_id:
                    continue
                limit = elbow if role == "FOREARM" else wrist
                low = 55.0 if role == "FOREARM" else 34.0
                bone["maxAngle"] = min(bone["maxAngle"], limit)
                bone["minAngle"] = max(bone["minAngle"], -low)
                by_id[bone["id"]].update(minAngle=bone["minAngle"], maxAngle=bone["maxAngle"])
            await session.write("skeleton", {"spec": spec}, op="put")
        await separate_fabric(session, skeleton, mounts, checkpoint)
        applied = [b["maxAngle"] for b in skeleton["bones"] if b["role"] == "FOREARM"]
        ranges.append({"elbow_max_deg": max(applied, default=0), "accepted": False})
        try:
            await fit_splits(session, skeleton)
        except (JointRangeError, RuntimeError) as exc:
            if (not isinstance(exc, JointRangeError) and "geometry_unsafe" not in str(exc)) or (
                not checkpoint
                or not checkpoint.is_file()
                or elbow <= 55
                or max(applied, default=0) <= 55
            ):
                raise
            ranges[-1]["reason"] = (
                "geometry_unsafe" if isinstance(exc, RuntimeError) else "joint_fold"
            )
        else:
            if "joint_fit" in skeleton:
                ranges[-1]["accepted"] = True
                skeleton["joint_fit"]["ranges"] = ranges
            return


def _pairs(skeleton):
    result = {}
    for side, arm in skeleton.get("registered_arm_anchors", {}).items():
        segments = arm.get("segments", ())
        if len(segments) == 3:
            letter = side[0].upper()
            result["ParamArm" + letter + "B"] = segments[:2]
            result["ParamHand" + letter] = segments[1:]
    return result


def _sweep(keys):
    """Test the complete 1° range, then a coupled gesture with weight transfer."""
    poses = [{}]
    for group in ("ParamArm", "ParamHand"):
        axes = [a for a in keys if a.startswith(group)]
        if not axes:
            continue
        bounds = {a: (min(keys[a]), max(keys[a])) for a in axes}
        for value in range(
            int(min(x[0] for x in bounds.values())), int(max(x[1] for x in bounds.values())) + 1
        ):
            poses.append({a: float(np.clip(value, lo, hi)) for a, (lo, hi) in bounds.items()})
    for t in np.linspace(0, 2 * np.pi, 60, endpoint=False):
        poses.append(
            {
                "ParamArmLA": 24 * np.sin(t - 0.4),
                "ParamArmLB": 32 * np.sin(t),
                "ParamHandL": 16 * np.sin(t + 0.7),
                "ParamSkelWeight": 0.13 * np.cos(t * 2),
                "ParamSkelCrouch": 0.075 * abs(np.cos(t)),
                "ParamArmRA": 26 * np.sin(t - 0.2),
                "ParamArmRB": 32 * np.sin(t),
                "ParamHandR": 16 * np.sin(t - 0.6),
            }
        )
    return poses


def _fit_pair(base, pair, frame, jacobian):
    rest = [base["xy"][k][0] for k in pair]
    pose = [base["xy"][k][frame] for k in pair]
    na, nb = map(len, rest)
    indices = np.arange(na + nb)
    # Only *actual* welds can share a displacement. A coincident pair at
    # rest may be deliberately independent when the limb bends.
    shared = (cdist(*rest) < 0.05) & (cdist(*pose) < 0.05)
    shared &= (shared.sum(1) == 1)[:, None] & (shared.sum(0) == 1)[None, :]
    ia, ib = np.nonzero(shared)
    indices[na + ib] = ia
    keep, inverse = np.unique(indices, return_inverse=True)
    triangles = inverse[np.vstack((base["tri"][pair[0]], base["tri"][pair[1]] + na))]
    original = np.vstack(rest)[keep]
    bent = np.vstack(pose)[keep]
    start = area(original, triangles)
    end = area(bent, triangles)
    ratio = 0.47
    if np.all((np.sign(start) * end > ratio * abs(start)) | (abs(start) < 0.2)):
        return [], 0.0
    offset = relax(original, bent, triangles, ratio)
    if not np.isfinite(offset).all():
        raise JointRangeError("无法稳定关节的共用三角形")
    out = []
    for name, delta in zip(pair, np.split(offset[inverse], [na]), strict=True):
        picked = np.flatnonzero(np.linalg.norm(delta, axis=1) > 0.015)
        if not len(picked):
            continue
        transform = jacobian[name][frame, picked]
        if np.any(np.linalg.cond(transform) > 1e4):
            raise JointRangeError(f"{name} 的关节校准轴退化")
        local = np.einsum("ni,nij->nj", delta[picked], np.linalg.inv(transform))
        if np.max(np.linalg.norm(local, axis=1)) > 0.25:
            raise JointRangeError(f"{name} 需要重新配准原画接缝")
        out.extend(changes_for(name, base["poses"][frame], picked, local))
    return out, float(np.linalg.norm(offset, axis=1).max())


async def fit_splits(session, skeleton):
    if not (pairs := _pairs(skeleton)) or not skeleton.get("skin_applied"):
        return
    targets = list(dict.fromkeys(m for pair in pairs.values() for m in pair))
    with TemporaryDirectory(prefix="arm-keyfit-") as folder:
        trial = Trial(session, folder)
        original = await trial.export("rest")
        base = await asyncio.to_thread(capture, original, targets, axes=pairs)
        sweep = _sweep(base["keys"])
        before = await asyncio.to_thread(capture, original, targets, poses=sweep)
        report = {
            "poses": len(sweep),
            "knots": base["keys"],
            "before": diagnose(before),
            "before_sha256": base["sha256"],
            "applied": False,
        }
        skeleton["joint_fit"] = report
        if not (report["before"] or diagnose(base)):
            report["after"] = {}
            return

        def probe(delta):
            return [
                {
                    "target": "mesh:" + target,
                    "key": pose,
                    "operations": [{"type": "translate", "delta": delta}],
                }
                for pose in base["poses"][1:]
                for target in pairs[next(iter(pose))]
            ]

        jacobian = await trial.derivatives(base, probe)
        changes = []
        peak = 0.0
        for i, pose in enumerate(base["poses"][1:], 1):
            pair = pairs[next(iter(pose))]
            moves, amount = _fit_pair(base, pair, i, jacobian)
            changes.extend(moves)
            peak = max(peak, amount)
        if not changes:
            raise JointRangeError("关节问题出现在关键形之间，需要重查采样间距")
        corrected = await trial.export("refit", changes)
        after = await asyncio.to_thread(
            capture, corrected, targets, poses=sweep + base["poses"][1:]
        )
        report.update(
            after=diagnose(after),
            after_sha256=after["sha256"],
            max_adjustment_px=round(peak, 4),
            key_edits=len(changes),
        )
        if report["after"]:
            raise JointRangeError(f"关节校准后仍检测到翻面 {report['after']}")
        await edit(session, changes, "沿肘腕重合绘面校正原生关键形")
        report["applied"] = True


async def gesture_limits(session, skeleton, params):
    """Stop the greeting inside the measured elbow range, including uncut arms.

    A pelvis/arm bone can expose a much wider nominal parameter than the
    painted mesh can actually carry. Reuse the split-joint rehearsal when
    available. For uncut limbs, check coupled shoulder/elbow/wrist poses on
    a temporary export and leave a margin before the first local inversion.
    """
    anchors = skeleton.get("registered_arm_anchors", {})
    side = gesture_side(skeleton, params)
    arm = anchors.get(side)
    if not arm:
        return {}
    label = side[0].upper()
    elbow = "ParamArm" + label + "B"
    if elbow not in params:
        return {}
    support = arm.get("segments", [])
    report = skeleton.get("joint_fit", {})
    if len(support) == 3 and report.get("after") == {} and elbow in report.get("knots", {}):
        high = max(report["knots"][elbow])
        return {elbow: {"source": "joint_fit", "max": min(128.0, high * 0.97)}}

    targets = support or [arm["mesh"]]
    high = min(130, int(params[elbow]["max"]))
    if high < 1:
        return {}
    angles = list(range(0, high + 1, 2))
    poses = [{}]
    for shoulder, hand in [(16, -12), (26, 28), (30, 0)]:
        for angle in angles:
            poses.append(
                {elbow: angle, "ParamArm" + label + "A": shoulder, "ParamHand" + label: hand}
            )
    with TemporaryDirectory(prefix="wave-reach-") as folder:
        moc = await Trial(session, folder).export("range")
        data = await asyncio.to_thread(capture, moc, targets, poses=poses)
    limits = []
    for mesh in targets:
        aa = area(data["xy"][mesh], data["tri"][mesh])
        valid = np.abs(aa[0]) >= 0.5
        if not valid.any():
            continue
        ratio = aa[1:, valid] / aa[0, valid]
        bad = np.any(ratio < 0.035, axis=1).reshape(-1, len(angles))
        first = np.flatnonzero(np.any(bad, axis=0))
        if len(first):
            limits.append(angles[int(first[0])])
    limit = min(limits) if limits else None
    return {
        elbow: {
            "source": "coupled_sweep",
            "first_unsafe": limit,
            "poses": len(poses),
            "max": max(0.0, limit * 0.88 - 2) if limit is not None else high * 0.96,
        }
    }
