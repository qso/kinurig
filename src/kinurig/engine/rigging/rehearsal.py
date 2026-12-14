"""Select a face fit using the gaze geometry in a freshly compiled runtime."""

import asyncio
import json
import subprocess

from ..qa.eye_spacing import measure_eye_spacing
from ..qa.head_pose import measure_head_pose
from ..qa.head_turn import measure_lateral_turn
from .profiles import profile_settings
from .psd2live_cli import Psd2LiveCli
from .psd2live_mcp import Psd2LiveMcpSession


def _seed_scale(previous, manifest, profile):
    """Order trials by the last successful fit of this exact painted face.

    Changing a fringe or an earring can expose an eye, so this never skips
    the native combined-pose rehearsal or reuses its previous measurements.
    """
    if previous is None:
        return None
    from ..pipeline import SOURCE
    from .paint_rehearsal import _rgba

    evidence = previous / "qa/layers.json"
    old = previous / SOURCE / "layout_manifest.json"
    if not evidence.is_file() or not old.is_file():
        return None
    prior = json.loads(evidence.read_bytes())
    features = prior.get("rig_features", {})
    if (
        features.get("motion_profile") != profile
        or features.get("head_pose", {}).get("status") != "pass"
    ):
        return None

    def signature(path):
        doc = json.loads(path.read_bytes())
        return doc["canvas"], [
            (
                layer.get("id"),
                layer["rect"],
                layer["tags"],
                _rgba(path.parent / layer["image"]["path"]),
            )
            for layer in doc["layers"]
            if not layer.get("reference")
            and "accessory" not in layer.get("tags", [])
            and {"face", "eye", "mouth", "nose", "ear", "brow"}.intersection(layer.get("tags", []))
        ]

    reference = signature(old)
    previous_scale = prior.get("face_rehearsal", {}).get("selected_scale")
    if reference[1] and reference == signature(manifest):
        return previous_scale
    # A density-only revision can use the old scale as a starting guess,
    # never its verdict. Require the same approved art and orbital geometry.
    detail = manifest.with_name("portrait-detail.json")
    if detail.is_file() and json.loads(detail.read_bytes()).get("method") != "keep_native":

        def anchors(path):
            data = json.loads(path.read_bytes())
            original = next((x for x in data["layers"] if x.get("reference")), None)
            if not original:
                return None
            marks = [
                (row.get("id"), row["rect"], row["tags"])
                for row in data["layers"]
                if not row.get("variant")
                and (row.get("tags") == ["face"] or {"eye", "white"} <= set(row.get("tags", [])))
            ]
            if len(marks) < 3:
                return None
            return data["canvas"], _rgba(path.parent / original["image"]["path"]), marks

        trusted = anchors(old)
        if trusted and trusted == anchors(manifest):
            return previous_scale
    return None


async def bind_with_rehearsal(cfg, manifest, work, profile, stage, *, previous=None):
    compiler = Psd2LiveCli(cfg.rigging)
    attempts, best = [], None
    limit = cfg.qa.max_auto_fix_rounds
    scales = [0.70**index for index in range(limit + 1)]
    seed = _seed_scale(previous, manifest, profile)
    if seed in scales:
        scales.remove(seed)
        scales.insert(0, seed)
    for index, scale in enumerate(scales):
        folder = work / f"fit-{index}"
        folder.mkdir()
        if index:
            stage(f"第 {index} 次重测转头、俯仰和眼口组合")
        project = folder / "character.psd2live"
        async with Psd2LiveMcpSession(cfg.rigging, folder / "store") as session:
            info = await session.import_layout_and_rig(
                manifest, project, folder / "poses.png", motion_profile=profile, face_scale=scale
            )
        if info["rig_features"].get("material_motion", {}).get("articulated"):
            from .hanging_fit import stabilize_hanging

            stage("测量垂饰的投影长度，校正横摆时的伸缩")
            await stabilize_hanging(cfg, folder, info)
        web = folder / "probe"
        web.mkdir()
        await asyncio.to_thread(compiler.export_target, project, "web", web)
        (web / "wallpaper_config.json").write_text(
            json.dumps(
                {
                    "modelPath": next(web.glob("*.p2lrt")).name,
                    "motionProfile": profile,
                    "partControls": [],
                }
            )
        )
        if info["rig_features"].get("skeleton", {}).get("enabled"):
            from .hip_calibration import stabilize_hips

            await stabilize_hips(cfg, folder, info)
        # Record the solver's starting projection. Only the selected rig is
        # eligible for the joint correction, after its pitch fit has settled.
        try:
            from .yaw_depth import measure_turn

            measured_yaw = await asyncio.to_thread(measure_turn, web)
            info["rig_features"]["yaw_projection"] = {
                "applied": False,
                "mode": "native_chebyshev",
                "sides": measured_yaw.get("sides", {}),
                "source_sha256": measured_yaw.get("model_sha256"),
            }
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
            info["rig_features"]["yaw_projection"] = {"applied": False, "reason": str(error)[:400]}
        eyes = await asyncio.to_thread(measure_eye_spacing, web)
        if eyes.get("status") == "review" and not all(
            eyes.get("checks", {}).get(key, True)
            for key in ("regular_pitch", "extended_pitch", "profile_pitch")
        ):
            from .eye_calibration import stabilize_pitch

            eyes = await stabilize_pitch(cfg, folder, info, profile, eyes)
        measured = eyes.get("summary", {})
        head = await asyncio.to_thread(
            measure_head_pose, web, profile, features=info["rig_features"]
        )
        lateral = {"status": "not_applicable"}
        if profile != "calm" and head.get("checks"):
            lateral = await asyncio.to_thread(
                measure_lateral_turn,
                web,
                manifest,
                folder / "lateral-turn.png",
                yaw=min(35, profile_settings(profile).head[0]),
                ear_mounts=info["rig_features"].get("far_ear_mounts", []),
            )
        head_failed = (
            head["status"] not in {"pass", "not_applicable"} or lateral["status"] == "review"
        )
        info["rig_features"]["head_pose"] = head
        attempts.append(
            {
                "face_scale": scale,
                "status": eyes["status"],
                "checks": eyes.get("checks", {}),
                "measurements": measured,
                "head_pose_status": head["status"],
                "head_pose_checks": head.get("checks", {}),
                "lateral_turn_status": lateral["status"],
                "lateral_turn_checks": lateral.get("checks", {}),
                "lateral_turn_measurements": lateral.get("measurements", {}).get("Current"),
            }
        )
        # Keep a usable nod and gaze. Reduce horizontal drift only if the vertical movements survive.
        checks = eyes.get("checks", {})
        score = (
            int(head_failed) + int(eyes["status"] == "review"),
            head_failed,
            sum(not ok for ok in lateral.get("checks", {}).values()),
            not checks.get("gaze_moves_inside_eye", False)
            or not checks.get("nod_moves_eyes", False),
            max(
                measured.get("pitch_iris_drift_pct", float("inf")),
                measured.get("pitch_white_drift_pct", float("inf")),
                measured.get("profile_pitch_drift_pct", 0.0),
            ),
        )
        if best is None or score < best[0]:
            best = score, folder, info, scale
        if head_failed and not head.get("checks"):
            break  # A missing runtime dependency cannot be repaired by changing the face.
        if not head_failed and (
            eyes["status"] != "review"
            or not measured
            or all(
                checks.get(k, True) for k in ("regular_pitch", "extended_pitch", "profile_pitch")
            )
        ):
            break
    _, folder, info, chosen_scale = best
    info["face_rehearsal"] = {"attempts": attempts, "selected_scale": chosen_scale}
    if "LegKick" in info.get("rig_features", {}).get("motions", []):
        from .foot_calibration import stabilize_footwear

        await stabilize_footwear(cfg, folder, info)
    if info["rig_features"].get("skeleton", {}).get("shoulder_clasps"):
        from .sleeve_registration import stabilize_sleeves

        await stabilize_sleeves(cfg, folder, info)
        if info["rig_features"].get("sleeve_registration", {}).get("applied"):
            async with Psd2LiveMcpSession(cfg.rigging, folder / "sleeve-poses") as session:
                await session.write(
                    "project", {"path": str((folder / "character.psd2live").resolve())}, op="open"
                )
                canvas = json.loads(manifest.read_bytes())["canvas"]
                await session.render_pose_sheets(canvas, info["items"], folder / "poses.png")
    if info["rig_features"].get("head_pose", {}).get("status") == "pass":
        from .turn_fit import fit_turn

        await fit_turn(cfg, folder, info, profile, manifest, stage)
    return folder, info
