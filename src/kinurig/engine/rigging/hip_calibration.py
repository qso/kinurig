"""Fit the thigh roots to measured belt travel in a fresh standing rig."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from ..qa.body_stance import measure_body_stance
from .part_controls import _base_meshes
from .psd2live_cli import Psd2LiveCli
from .psd2live_mcp import Psd2LiveMcpSession


def _travel(report):
    """Accept coherent, signed yaw drift only. Never turn a roll or crouch into yaw."""
    if report.get("checks", {}).get("hip_registration") is not False:
        return None
    rows = [report["poses"][f"body_x_{k}"].get("seam") for k in ("neg", "pos")]
    if not all(rows):
        return None
    shifts = [r["belt_dx_px"] - (r["left_root_dx_px"] + r["right_root_dx_px"]) / 2 for r in rows]
    if shifts[0] * shifts[1] >= 0 or abs(sum(shifts)) > 0.30 * max(map(abs, shifts)):
        return None
    amount = 0.97 * (shifts[1] - shifts[0]) / 2
    if not 0.035 <= abs(amount) / report["leg_length_px"] <= 0.125:
        return None
    return round(amount) if abs(amount) >= 10 else round(amount, 1)


async def _bind(session, measured, travel):
    ids = measured["meshes"]
    widths = measured["leg_widths_px"]
    meshes = await _base_meshes(session)
    owners = {p["target"].removeprefix("mesh:"): name for name, p in meshes.items()}
    legs = [ids["screen_right_leg"], ids["screen_left_leg"]]
    if any(m not in owners or widths[m] <= 0 for m in legs):
        raise ValueError("腿部原生网格与测量记录不一致")
    shapes = []
    for mesh in legs:
        layer = owners[mesh]
        await session.write(
            "swing",
            {
                "id": "HipFit" + layer,
                "name": "髋关节跟随 · " + layer,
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
        # The new warp has its own local scale. Inspect it after wrapping.
        obj, _ = await session.call(
            "workspace_call", {"target": "mesh:" + mesh, "limit": 1}, operation="mesh_get_topology"
        )
        l, t, r, b = obj["bounds"]
        if b <= t or r <= l:
            raise ValueError("腿部挂点变形范围为空")
        dx = travel * (r - l) / max(1, round(widths[mesh]))
        for sign in (-1, 1):
            shapes.append(
                {
                    "target": "warp:" + parent,
                    "value": 10 * sign,
                    "operations": [
                        {
                            "type": "translate",
                            "delta": [sign * dx, 0],
                            "selection": {
                                "center": [(l + r) / 2, t],
                                "radius": 0.61 * (b - t),
                                "feather": 0.52 * (b - t),
                            },
                        }
                    ],
                }
            )
    await session.write("author_axis", {"parameter": {"id": "ParamBodyAngleX"}, "shapes": shapes})


async def stabilize_hips(cfg, folder: Path, info):
    """Accept a new project only with less slip, intact legs and planted ankles."""
    web, project = folder / "probe", folder / "character.psd2live"
    before = await asyncio.to_thread(measure_body_stance, web)
    features = info["rig_features"]
    report = features["hip_calibration"] = {"applied": False, "before": before.get("summary", {})}
    travel = _travel(before)
    if not travel:
        return
    with TemporaryDirectory(prefix="hips-", dir=folder) as temp:
        trial = Path(temp)
        candidate = trial / project.name
        async with Psd2LiveMcpSession(cfg.rigging, trial / "store") as session:
            await session.write("project", {"path": str(project.resolve())}, op="open")
            await _bind(session, before, travel)
            await session.write("project", {"path": str(candidate.resolve())}, op="save_as")
        out = trial / "probe"
        out.mkdir()
        await asyncio.to_thread(Psd2LiveCli(cfg.rigging).export_target, candidate, "web", out)
        shutil.copyfile(web / "wallpaper_config.json", out / "wallpaper_config.json")
        after = await asyncio.to_thread(measure_body_stance, out)
        report.update(after=after.get("summary", {}), root_travel_px=travel)
        old, new = report["before"], report["after"]
        if (
            after.get("status") == "pass"
            and after.get("meshes") == before["meshes"]
            and new.get("max_hip_slip_px", float("inf")) < old["max_hip_slip_px"] * 0.6
            and new["max_ankle_drift_px"]
            <= old["max_ankle_drift_px"] + max(1, 0.002 * before["leg_length_px"])
        ):
            candidate.replace(project)
            for path in out.iterdir():
                if path.is_file():
                    path.replace(web / path.name)
            report["applied"] = True
