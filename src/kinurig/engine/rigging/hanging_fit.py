"""Bounded length compensation, measured on the individual model in Cubism."""

import hashlib
import tempfile
from pathlib import Path

import numpy as np

from ..cubism_view.runtime import prepare_runtime
from ..qa.hanging_motion import INSTALL

_SAMPLE = """
async () => {
 const sdk=window.CubismStudioSDK;
 sdk.CubismFramework.startUp();
 const bytes=await (await fetch('/character.moc3')).arrayBuffer();
 sdk.CubismFramework.initialize(Math.max(64*1024*1024,Math.ceil(bytes.byteLength*4/65536)*65536));
 const moc=sdk.CubismMoc.create(bytes,true);
 window.subject=moc.createModel();
 window.measure=()=>[];
 subject.update();
}
"""
_SWEEP = """
()=>{
 const m=subject;
 const params=Array.from({length:m.getParameterCount()},(_,i)=>m.getParameterId(i).getString().s);
 const rows=[];
 measure();
 for(const [axis,limit] of [['ParamBodyAngleX',.65],['ParamPendantArc',.5]]){
   const i=params.indexOf(axis);
   if(i<0||m.getParameterDefaultValue(i)!==0)continue;
   for(const end of [m.getParameterMinimumValue(i),m.getParameterMaximumValue(i)]){
     for(const f of [.3,.6,1]){
       const value=limit*f*end;
       m.setParameterValueByIndex(i,value);m.update();measure();
       rows.push({axis,end,value});
     }
   }
   m.setParameterValueByIndex(i,0);m.update();
 }
 return {rows,tracks:hangingSamples().tracks.map(t=>t[0])};
}
"""


def measure(moc, meshes):
    from playwright.sync_api import Error, sync_playwright

    with tempfile.TemporaryDirectory() as td, sync_playwright() as pw:
        sdk = Path(td) / "sdk"
        prepare_runtime(sdk)
        try:
            browser = pw.chromium.launch(channel="chrome")
        except Error:
            browser = pw.chromium.launch()
        page = browser.new_page()
        page.route(
            "http://rig.local/**",
            lambda r: (
                r.fulfill(path=moc)
                if r.request.url.endswith("/character.moc3")
                else r.fulfill(body="<html></html>", content_type="text/html")
            ),
        )
        page.goto("http://rig.local/")
        page.add_script_tag(path=str(sdk / "core.js"))
        page.wait_for_function("window.Live2DCubismCore?.Version?.csmGetVersion() > 0")
        page.add_script_tag(path=str(sdk / "framework.js"))
        page.evaluate(_SAMPLE)
        page.evaluate(INSTALL, {"strands": [[m] for m in meshes], "pairs": [], "shadows": {}})
        result = page.evaluate(_SWEEP)
        browser.close()
    tracks = np.asarray(result["tracks"])
    length = np.linalg.norm(tracks[:, :, -1] - tracks[:, :, 0], axis=2)
    errors = length[1:] / length[0] - 1
    if not np.isfinite(errors).all():
        raise ValueError("无法复核垂饰尺度")
    for row, values in zip(result["rows"], errors, strict=True):
        row["error"] = dict(zip(meshes, values.tolist(), strict=True))
    return {"sha256": hashlib.sha256(moc.read_bytes()).hexdigest(), "samples": result["rows"]}


def fit(samples, plans):
    from collections import defaultdict

    axes = defaultdict(list)
    for row in samples:
        axes[(row["axis"], row["end"])].append(row)
    result = {}
    for mesh in plans:
        for (axis, end), rows in axes.items():
            u = np.array([r["value"] / end for r in rows])
            e = np.array([r["error"][mesh] for r in rows])
            if len(rows) < 3 or max(abs(e)) > 0.05:
                continue
            # Zero at rest. Use a bounded least-squares inverse of the measured
            # slope for this side only. Never extrapolate a large foreshortening.
            step = float(np.clip(-u @ e / (u @ u), -0.032, 0.032))
            if abs(step) < 0.002 or np.linalg.norm(e + u * step) > 0.75 * np.linalg.norm(e):
                continue
            result.setdefault(mesh, {}).setdefault(axis, {})[end] = round(step, 6)
    return result


async def compensate(session, plans, corrections):
    from .flow_mesh import topology
    from .part_controls import _base_meshes

    shapes = {}
    for mesh in corrections:
        key = hashlib.sha256(mesh.encode()).hexdigest()[:10]
        await session.write(
            "swing",
            {
                "id": "Span" + key,
                "name": "垂饰定长 · " + plans[mesh]["layer"],
                "targets": [mesh],
                "fulcrum": "top",
                "kind": "lateral",
                "segments": 1,
                "magnitude": 0.0,
                "physics_enabled": False,
            },
            op="put",
        )
    objects = await _base_meshes(session)
    for mesh, axes in corrections.items():
        parent = objects[plans[mesh]["layer"]]["parentId"]
        v, _, _ = await topology(session, mesh)
        pivot = [0.5, float(v[:, 1].min() + 0.05 * np.ptp(v[:, 1]))]
        for axis, keys in axes.items():
            for end, step in keys.items():
                shapes.setdefault(axis, []).append(
                    {
                        "target": "warp:" + parent,
                        "value": end,
                        "operations": [
                            {"type": "scale", "factors": [1.0, 1.0 + step], "pivot": pivot}
                        ],
                    }
                )
    for axis, rows in shapes.items():
        for i in range(0, len(rows), 64):
            await session.write(
                "author_axis", {"parameter": {"id": axis}, "shapes": rows[i : i + 64]}
            )


def evaluate(before, after, corrections):
    def rms(data, mesh):
        return float(np.sqrt(np.mean([r["error"][mesh] ** 2 for r in data["samples"]])))

    if not before["samples"] or [(r["axis"], r["value"]) for r in before["samples"]] != [
        (r["axis"], r["value"]) for r in after["samples"]
    ]:
        raise ValueError("垂饰校准前后的原生姿势不同")
    metrics = {
        mesh: {"before": rms(before, mesh), "after": rms(after, mesh)} for mesh in corrections
    }
    accept = bool(metrics) and all(row["after"] < 0.85 * row["before"] for row in metrics.values())
    return {
        "applied": accept,
        "rms": metrics,
        "before": before,
        "after": after,
        "correction": corrections,
    }


async def stabilize_hanging(cfg, folder, info):
    """Only replace a candidate if both motion axes together improve on every fitted mesh."""
    import asyncio

    from .psd2live_cli import Psd2LiveCli
    from .psd2live_mcp import Psd2LiveMcpSession

    materials = info["rig_features"].get("material_motion", {})
    plans = materials.get("articulated", {})
    if not plans or not cfg.outputs.vtube_studio:
        return
    project = folder / "character.psd2live"
    compiler = Psd2LiveCli(cfg.rigging)

    def sample(path, dest):
        dest.mkdir()
        compiler.export_target(path, "vtube-studio", dest)
        return measure(dest / "character.moc3", plans)

    with tempfile.TemporaryDirectory(dir=folder) as td:
        tmp = Path(td)
        before = await asyncio.to_thread(sample, project, tmp / "initial")
        corrections = fit(before["samples"], plans)
        if not corrections:
            materials["length_fit"] = {"applied": False, "before": before}
            return
        revised = tmp / project.name
        async with Psd2LiveMcpSession(cfg.rigging, tmp / "store") as session:
            await session.write("project", {"path": str(project.resolve())}, op="open")
            await compensate(session, plans, corrections)
            await session.write("project", {"path": str(revised.resolve())}, op="save_as")
        after = await asyncio.to_thread(sample, revised, tmp / "refit")
        audit = evaluate(before, after, corrections)
        materials["length_fit"] = audit
        if audit["applied"]:
            revised.replace(project)
