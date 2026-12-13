"""Measure and correct horizontal binocular drift without changing the jaw or the yaw fit."""

import asyncio
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

from ..qa.eye_spacing import measure_eye_spacing
from ..qa.native_solver import sample_native
from .psd2live_cli import Psd2LiveCli
from .psd2live_mcp import Psd2LiveMcpSession


def _sample(web, meshes, angles):
    data = sample_native(
        web,
        Path(__file__).with_name("pitch_samples.cjs"),
        args=(json.dumps({"meshes": meshes, "angles": angles}),),
    )
    return {p["y"]: (p["iris"] + p["white"]) / 2 for p in data["rows"]}


async def _orbits(session, meshes):
    parents = []
    for mesh in meshes:
        row, _ = await session.call("workspace_inspect", {"target": "mesh:" + mesh})
        parents.append([i["target"] for i in row["inherited"] if i["target"].startswith("warp:")])
    # Each iris and its white share an eye-specific parent below the binocular,
    # face and neck rigs. Preserve the entire lid, gaze and highlight subtree.
    orbits, keys = [], set()
    for side in (0, 1):
        candidate = next(
            (
                p
                for p in parents[side]
                if p in parents[side + 2]
                and p not in parents[1 - side]
                and p not in parents[3 - side]
            ),
            None,
        )
        if candidate is None:
            return [], []
        row, _ = await session.call("workspace_inspect", {"target": candidate})
        values = row.get("axes", {}).get("ParamAngleY", [])
        if not values or 0 not in values:
            return [], []
        keys.update(y for y in values if y != 0)
        orbits.append(candidate)
    return orbits, sorted(keys)


async def _write_pose(cfg, original, target, changes, orbits):
    async with Psd2LiveMcpSession(cfg.rigging, target.parent / "store") as session:
        await session.write("project", {"path": str(original.resolve())}, op="open")
        shapes = [
            {
                "target": orbit,
                "value": angle,
                "operations": [{"type": "translate", "delta": [round(sign * dx, 7), 0]}],
            }
            for orbit, sign in zip(orbits, (-1, 1), strict=True)
            for angle, dx in changes.items()
        ]
        await session.write("author_axis", {"parameter": {"id": "ParamAngleY"}, "shapes": shapes})
        await session.write("project", {"path": str(target.resolve())}, op="save_as")


def _drift(qa):
    m = qa.get("summary", {})
    # Calm rigs have no additional profile-only sweep beyond the shared probes.
    return max(
        m.get("pitch_white_drift_pct", math.inf),
        m.get("pitch_iris_drift_pct", math.inf),
        m.get("extended_drift_pct", math.inf),
        m.get("profile_pitch_drift_pct", 0.0),
    )


async def stabilize_pitch(cfg, folder, info, profile, eyes):
    """Commit a measured eye-only correction only when the finished WASM improves."""
    checks = eyes.get("checks", {})
    meshes = eyes.get("meshes", [])
    if (
        len(meshes) != 4
        or not checks
        or all(checks.get(k, True) for k in ("regular_pitch", "extended_pitch", "profile_pitch"))
    ):
        return eyes
    report = {
        "profile": profile,
        "method": "Opposing horizontal translation of the shared iris and sclera carriers on their native pitch keys",
        "before_max_pct": _drift(eyes),
        "applied": False,
    }
    info.setdefault("rig_features", {})["eye_calibration"] = report
    project = folder / "character.psd2live"
    probe = folder / "probe"
    compiler = Psd2LiveCli(cfg.rigging)
    with tempfile.TemporaryDirectory(dir=folder, prefix="orbits-") as temp:
        root = Path(temp)
        try:
            async with Psd2LiveMcpSession(cfg.rigging, root / "inspect") as session:
                await session.write("project", {"path": str(project.resolve())}, op="open")
                orbits, keys = await _orbits(session, meshes)
            if not keys or len(keys) > 20:
                report["reason"] = "No symmetric eye-specific pitch deformers"
                return eyes
            baseline = await asyncio.to_thread(_sample, probe, meshes, keys)
            # A small known translation measures this model's actual local-to-pixel
            # scale at each knot, including projection, mirrored art and inherited skinning.
            unit = 0.055
            test = root / "unit"
            test.mkdir()
            await _write_pose(
                cfg, project, test / "character.psd2live", {k: unit for k in keys}, orbits
            )
            await asyncio.to_thread(
                compiler.export_target, test / "character.psd2live", "web", test
            )
            response = await asyncio.to_thread(_sample, test, meshes, keys)
            scale = {k: (response[k] - baseline[k]) / unit for k in keys}
            if any(not math.isfinite(v) or abs(v) < 0.5 for v in scale.values()):
                report["reason"] = "A pitch key did not respond to an orbit adjustment"
                return eyes
            shifts = {
                k: max(-0.25, min(0.25, (baseline[0] - baseline[k]) / scale[k])) for k in keys
            }
            candidate = root / "corrected"
            candidate.mkdir()
            corrected = candidate / "character.psd2live"
            await _write_pose(cfg, project, corrected, shifts, orbits)
            await asyncio.to_thread(compiler.export_target, corrected, "web", candidate)
            shutil.copyfile(probe / "wallpaper_config.json", candidate / "wallpaper_config.json")
            final = await asyncio.to_thread(measure_eye_spacing, candidate)
            report.update(native_keys=keys, translation=shifts, after_max_pct=_drift(final))
            if _drift(final) >= _drift(eyes) or not all(
                final.get("checks", {}).get(k, False)
                for k in ("isolated_gaze_and_body", "nod_moves_eyes", "gaze_moves_inside_eye")
            ):
                report["reason"] = "Candidate did not preserve nod and gaze while reducing drift"
                return eyes
            sheets = root / "sheets"
            sheets.mkdir()
            if (folder / "poses.png").is_file():
                async with Psd2LiveMcpSession(cfg.rigging, root / "grid-store") as session:
                    await session.write("project", {"path": str(corrected.resolve())}, op="open")
                    state, _ = await session.call("workspace_inspect", {"scope": "project"})
                    width, height = state["canvas"]
                    await session.render_pose_sheets(
                        {"width": width, "height": height}, info["items"], sheets / "poses.png"
                    )
            # Both artifacts are temporary build candidates until all project QA gates pass.
            corrected.replace(project)
            for f in candidate.iterdir():
                if f.is_file():
                    f.replace(probe / f.name)
            for sheet in sheets.iterdir():
                sheet.replace(folder / sheet.name)
            report["applied"] = True
            return final
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
            report["reason"] = str(exc)[:500]
            return eyes
