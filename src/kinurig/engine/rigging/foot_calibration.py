"""Fit a kick to the exported foot and shin geometry while preserving its travel."""

import asyncio
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .performance import _scale_motion_curves
from .psd2live_cli import Psd2LiveCli
from .psd2live_mcp import Psd2LiveMcpSession


def _measure(web, feet, fit):
    driver = Path(__file__).with_name("kick_sample.cjs")
    result = subprocess.run(
        ["node", str(driver), str(web), "fit" if fit else "verify"],
        input=json.dumps(feet),
        text=True,
        capture_output=True,
        check=False,
        timeout=90,
    )
    if result.returncode:
        raise RuntimeError(f"鞋部踢腿几何检测失败：{result.stderr.strip()}")
    return json.loads(result.stdout)


async def stabilize_footwear(cfg, folder, info):
    """Check all LegKick frames; replace a temporary project only after re-export proves the fix."""
    features = info.get("rig_features", {})
    feet = {}
    legs = {}
    for bone in features.get("skeleton", {}).get("bones", []):
        role = bone.get("role")
        if role not in {"FOOT", "THIGH", "SHIN"} or not bone.get("drawables"):
            continue
        suffix = {"LEFT": "L", "RIGHT": "R"}.get(bone.get("side"))
        if suffix:
            (feet if role == "FOOT" else legs).setdefault("ParamFoot" + suffix, []).extend(
                bone["drawables"]
            )
    if not feet or "LegKick" not in features.get("motions", []):
        return {"status": "not_applicable"}
    web = folder / "probe"
    project = folder / "character.psd2live"
    anatomy = {"feet": feet, "legs": legs}
    result = await asyncio.to_thread(_measure, web, anatomy, True)
    features["footwear_calibration"] = result
    if not result.get("gains") or result["status"] != "review":
        return result
    with TemporaryDirectory(prefix="kick-fit-", dir=folder) as tmp:
        work = Path(tmp)
        candidate = work / "character.psd2live"
        async with Psd2LiveMcpSession(cfg.rigging, work / "store") as session:
            await session.write("project", {"path": str(project.resolve())}, op="open")
            await _scale_motion_curves(session, "show_legkick", result["gains"])
            await session.write("project", {"path": str(candidate.resolve())}, op="save_as")
        out = work / "web"
        out.mkdir()
        await asyncio.to_thread(Psd2LiveCli(cfg.rigging).export_target, candidate, "web", out)
        verified = await asyncio.to_thread(_measure, out, anatomy, False)
        result["after"] = verified.get("before", {})
        # Check the emitted clip with no parameter overrides, including the travel of the support foot.
        keeps_travel = all(
            result["after"].get(mesh, {}).get("travel_px", 0) >= geometry["travel_px"] * 0.80
            for mesh, geometry in result["before"].items()
            if any(mesh in group for group in feet.values())
        )
        if verified["status"] == "pass" and keeps_travel:
            candidate.replace(project)
            shutil.copyfile(out / "character.p2lrt", web / "character.p2lrt")
            result["status"] = "pass"
    return result
