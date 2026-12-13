"""Author differential projection on the existing shared facial carriers at large yaw."""

import asyncio
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

from ..qa.native_solver import sample_native
from .part_controls import _base_meshes
from .psd2live_cli import Psd2LiveCli
from .psd2live_mcp import Psd2LiveMcpSession


def measure_turn(web):
    try:
        return sample_native(web, Path(__file__).parents[1] / "qa/yaw_paint.cjs")
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        return {
            "status": "not_measured",
            "reason": (getattr(error, "stderr", None) or str(error))[:400],
        }


def _weights(sides):
    def limit(value):
        return min(1.0, max(0.0, value))

    result = {}
    for angle, side in sides.items():
        # Width is divided by the *same model's* neutral width ratio. Parallax
        # is projection relative to its own eye centers in units of eye spacing.
        eye = limit((side["far_near_ratio"] - 0.60) / 0.16)
        nose = limit((0.213 - side["nose_parallax"]) / 0.08)
        mouth = limit((0.092 - side["lip_parallax"]) / 0.05)
        if side["nose_parallax"] < -0.02:
            continue  # A reversed yaw axis needs a different fit.
        if eye > 0.25 or nose > 0.35 or mouth > 0.50:
            result[int(angle)] = {
                "eye": eye,
                "brow": eye,
                "nose": nose,
                "mouth": mouth,
                "face": min(eye, nose),
            }
    return result


def _operations(kind, sign, f):
    if kind in {"eye", "brow"}:
        amount = 0.245 if kind == "eye" else 0.165
        # The inner corner is under the bridge. Narrow the outer half of the
        # far orbit while the blink, iris, line and catchlights stay together.
        return [
            {
                "type": "scale",
                "factors": [1 - amount * f, 1],
                "pivot": [0.30 if sign > 0 else 0.70, 0.50],
            }
        ]
    if kind == "face":
        return [
            {
                "type": "translate",
                "delta": [round(-0.012 * f * sign, 6), 0],
                "selection": {
                    "center": [0.76 if sign > 0 else 0.24, 0.77],
                    "radius": 0.23,
                    "feather": 0.13,
                },
            }
        ]
    dx = (0.113 if kind == "nose" else 0.049) * f * sign
    ops = [{"type": "translate", "delta": [round(dx, 6), 0]}]
    if kind == "mouth":
        ops.append({"type": "scale", "factors": [1 - 0.045 * f, 1], "pivot": [0.5, 0.5]})
    return ops


async def apply_turn_depth(session, measured):
    """Apply a measured baseline to a rig with the same facial mesh IDs and carriers."""
    if measured.get("status") != "measured" or not (weights := _weights(measured["sides"])):
        return {"applied": False, "reason": "已有转头投影或缺少独立鼻、口、双眼绘面"}
    ids = measured["ids"]
    meshes = await _base_meshes(session)
    known = {record["target"].removeprefix("mesh:") for record in meshes.values()}
    targets = []
    for angle, side in measured["sides"].items():
        suffix = "L" if side["far"] == ids["eyeL"] else "R"
        targets.append(("eye", side["far"], int(angle)))
        brow = next((i for i in sorted(known) if i.startswith("ArtMeshEyebrow" + suffix)), None)
        if brow:
            targets.append(("brow", brow, int(angle)))
    targets += [
        (key, ids[part], 0) for key, part in (("nose", "nose"), ("mouth", "lips"), ("face", "face"))
    ]
    owned, shapes = set(), []
    for kind, mesh, for_angle in targets:
        if mesh not in known:
            return {"applied": False, "reason": "工程的面部网格与测量不一致"}
        row, _ = await session.call("workspace_inspect", {"target": "mesh:" + mesh})
        target = next(
            (
                r["target"]
                for r in row.get("inherited", [])
                if r["target"].startswith("warp:") and "ParamAngleX" in r.get("parameters", [])
            ),
            None,
        )
        if not target or target in owned:
            return {"applied": False, "reason": "没有可独立绑定的眼眶、鼻梁和嘴部载体"}
        for companion in measured.get("companions", {}).get(mesh, []):
            child, _ = await session.call("workspace_inspect", {"target": "mesh:" + companion})
            if not any(r["target"] == target for r in child.get("inherited", [])):
                return {"applied": False, "reason": f"{mesh} 和 {companion} 未共用同一侧转载体"}
        owned.add(target)
        warp, _ = await session.call("workspace_inspect", {"target": target})
        keys = warp.get("axes", {}).get("ParamAngleX", [])
        for angle in keys:
            direction = 30 if angle > 0 else -30
            if not angle or direction not in weights or (for_angle and for_angle != direction):
                continue
            strength = weights[direction][kind] * min(1.22, (abs(angle) / 30) ** 1.3)
            if strength:
                shapes.append(
                    {
                        "target": target,
                        "value": angle,
                        "operations": _operations(kind, math.copysign(1, angle), strength),
                    }
                )
    if not shapes:
        return {"applied": False, "reason": "该模型的载体未提供可校准的水平转角"}
    for start in range(0, len(shapes), 64):
        await session.write(
            "author_axis",
            {"parameter": {"id": "ParamAngleX"}, "shapes": shapes[start : start + 64]},
        )
    return {"applied": True, "authored_keys": len(shapes), "strengths": weights}


async def write_turn_project(cfg, original, output, measured):
    output.parent.mkdir(parents=True, exist_ok=True)
    async with Psd2LiveMcpSession(cfg.rigging, output.parent / "turn-store") as session:
        await session.write("project", {"path": str(original.resolve())}, op="open")
        applied = await apply_turn_depth(session, measured)
        if applied["applied"]:
            await session.write("project", {"path": str(output.resolve())}, op="save_as")
    return applied


async def calibrate_turn(cfg, folder, info, profile, manifest):
    if profile not in {"lively", "dancer"}:
        return
    web = folder / "probe"
    before = await asyncio.to_thread(measure_turn, web)
    report = {
        "applied": False,
        "before": before.get("sides", {}),
        "source_sha256": before.get("model_sha256"),
    }
    info["rig_features"]["yaw_projection"] = report
    if before.get("status") != "measured" or not _weights(before["sides"]):
        return
    from ..qa.head_turn import measure_lateral_turn

    with tempfile.TemporaryDirectory(dir=folder, prefix="yaw-") as temp:
        trial = Path(temp)
        original = folder / "character.psd2live"
        revised = trial / "character.psd2live"
        authored = await write_turn_project(cfg, original, revised, before)
        if not authored["applied"]:
            report["reason"] = authored["reason"]
            return
        runtime = trial / "web"
        runtime.mkdir()
        await asyncio.to_thread(Psd2LiveCli(cfg.rigging).export_target, revised, "web", runtime)
        shutil.copyfile(web / "wallpaper_config.json", runtime / "wallpaper_config.json")
        after = await asyncio.to_thread(measure_turn, runtime)
        sides = after.get("sides", {})
        if len(sides) != 2:
            return
        report["after"] = sides
        current = after["surfaces"]["0"]
        drift = max(
            abs(current[k][v] - form[v])
            for k, form in before["surfaces"]["0"].items()
            for v in ("x", "width")
        )
        valid = all(
            0.42 <= v["far_near_ratio"] <= 0.94
            and -0.02 < v["lip_parallax"] < 0.18
            and 0.06 < v["nose_parallax"] < 0.31
            for v in sides.values()
        )
        if not valid or drift > 0.25:
            report["reason"] = "侧转绘面或中性投影超出范围"
            return
        lateral = await asyncio.to_thread(
            measure_lateral_turn,
            runtime,
            manifest,
            yaw=35,
            ear_mounts=info["rig_features"].get("far_ear_mounts", []),
        )
        if lateral["status"] != "pass":
            report["reason"] = "远耳、唇线或下颌验证未通过"
            return
        if (folder / "poses.png").is_file():
            async with Psd2LiveMcpSession(cfg.rigging, trial / "sheets") as session:
                await session.write("project", {"path": str(revised.resolve())}, op="open")
                canvas = json.loads(manifest.read_bytes())["canvas"]
                await session.render_pose_sheets(canvas, info["items"], trial / "poses.png")
            for picture in trial.glob("*.png"):
                picture.replace(folder / picture.name)
        revised.replace(original)
        for output in runtime.iterdir():
            if output.is_file():
                output.replace(web / output.name)
        report.update(authored, verified_sha256=after.get("model_sha256"), neutral_delta_px=drift)
