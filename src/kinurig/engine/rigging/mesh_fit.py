"""Fit existing Cubism keyforms from the movement of their rendered vertices.

The compiler's local coordinate frames differ in direction and scale even
at opposite sides of a single weld. Probe exact keys on temporary copies.
Only replay a candidate on the actual session after measuring the exported
MOC at intermediate positions as well as the edited keys.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import minimize

from .flow_mesh import apply
from .hanging_fit import _SAMPLE, prepare_runtime
from .psd2live_cli import Psd2LiveCli

_SAMPLE_POSES = """
({targets, axes, poses}) => {
 const m = subject, unit = m.getPixelsPerUnit();
 const ids = Array.from({length:m.getDrawableCount()}, (_,i) => m.getDrawableId(i).getString().s);
 const names = Array.from({length:m.getParameterCount()}, (_,i) => m.getParameterId(i).getString().s);
 const defaults = names.map((_,i) => m.getParameterDefaultValue(i));
 const keys = {};
 for (const axis of axes) {
   const i = names.indexOf(axis);
   if (i < 0) throw Error('Missing parameter '+axis);
   keys[axis] = Array.from(m.getModel().parameters.keyValues[i]);
 }
 if (!poses) poses = [{},...axes.flatMap(k=>keys[k].filter(x=>x!==0).map(x=>({[k]:x})))];
 const drawables = targets.map(id => {
   const i=ids.indexOf(id);
   if (i < 0) throw Error('Missing drawable '+id);
   return {id, i, tri:Array.from(m.getDrawableVertexIndices(i)), positions:[]};
 });
 const indices = Object.fromEntries(names.map((name,i)=>[name,i]));
 for (const pose of poses) {
   for (let i=0;i<names.length;i++) m.setParameterValueByIndex(i,defaults[i]);
   for (const [axis,value] of Object.entries(pose)) {
     if (indices[axis]!==undefined) m.setParameterValueByIndex(indices[axis],value);
   }
   m.update();
   for (const entry of drawables) {
     entry.positions.push(Array.from(m.getDrawableVertexPositions(entry.i), x=>x*unit));
   }
 }
 return {drawables, poses, keys};
}
"""


def capture(moc, targets, axes=(), poses=None):
    """Run the actual native drawables, without animation or idle inputs."""
    from playwright.sync_api import Error, sync_playwright

    with TemporaryDirectory() as td, sync_playwright() as pw:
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
        page.wait_for_function("window.Live2DCubismCore?.Version?.csmGetVersion()>0")
        page.add_script_tag(path=str(sdk / "framework.js"))
        page.evaluate(_SAMPLE)
        result = page.evaluate(
            _SAMPLE_POSES, {"targets": list(targets), "axes": list(axes), "poses": poses}
        )
        browser.close()
    length = len(result["poses"])
    xy, tri = {}, {}
    for m in result.pop("drawables"):
        k = m["id"]
        xy[k] = np.asarray(m["positions"]).reshape(length, -1, 2)
        tri[k] = np.asarray(m["tri"], dtype=int).reshape(-1, 3)
        if not np.isfinite(xy[k]).all() or len(tri[k]) == 0:
            raise ValueError(f"{k} 原生网格坐标无效")
    return dict(result, xy=xy, tri=tri, sha256=hashlib.sha256(moc.read_bytes()).hexdigest())


def area(v, t):
    """Signed area for a single pose or an entire sequence of poses."""
    a, b, c = (v[..., idx, :] for idx in t.T)
    u, w = b - a, c - a
    return 0.5 * (u[..., 0] * w[..., 1] - u[..., 1] * w[..., 0])


def diagnose(data):
    """Count direction reversals at the same half-pixel floor as native QA."""
    report = {}
    for key, t in data["tri"].items():
        signed = area(data["xy"][key], t)
        failed = (signed * signed[0] < 0) & (abs(signed[0]) >= 0.5)
        if failed.any():
            report[key] = {
                "frames": int(failed.any(1).sum()),
                "first": data["poses"][int(np.flatnonzero(failed.any(1))[0])],
                "max_fold_px2": round(float(abs(signed[failed]).max()), 4),
            }
    return report


def relax(rest, pose, triangles, ratio):
    """Find a small displacement that restores orientation and some width.

    Signed area divided by the longest edge is proportional to altitude.
    Using that distance in the penalty gives long and short edges similar
    treatment. Penalize compression on one side only, preserving every
    healthy part of the authored bend.
    """
    ref = area(rest, triangles)
    direction = np.sign(ref)
    q = pose[triangles]
    size = np.linalg.norm(q - np.roll(q, 1, axis=1), axis=2).max(1)
    normal = 0.5 * np.maximum(size, 1.0)
    target = ratio * np.minimum(abs(ref), normal * 2)
    orientation = direction / normal
    minimum = target / normal

    def objective(u, stiffness):
        v = pose + u.reshape(-1, 2)
        points = v[triangles]
        residual = np.minimum(area(v, triangles) * orientation - minimum, 0)
        g = stiffness * residual * orientation
        opposite = points[:, [1, 2, 0]] - points[:, [2, 0, 1]]
        deriv = opposite[:, :, ::-1] * np.array([0.5, -0.5])
        gradient = u.copy().reshape(-1, 2)
        np.add.at(gradient, triangles, deriv * g[:, None, None])
        return 0.5 * (np.dot(u, u) + stiffness * np.dot(residual, residual)), gradient.ravel()

    x = np.zeros(pose.size)
    for stiffness in (45.0, 900.0, 9000.0, 90000.0):
        y = minimize(
            objective,
            x,
            args=(stiffness,),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 800, "ftol": 1e-11, "gtol": 1e-8},
        )
        x = y.x
        if np.all(area(pose + x.reshape(-1, 2), triangles) * direction >= target * 0.72):
            break
    return x.reshape(-1, 2)


def relative_deltas(vertices, indices, movements):
    """Normalize each block in the space that exists when it is applied.

    A deform operation accepts sixteen vertex edits. The next operation
    reads the bounds *after* the preceding block. On thin eyelid meshes a
    shifted extremum can otherwise distort a later update by over 10%.
    """
    current = np.array(vertices, dtype=float, copy=True)
    result = np.empty_like(movements, dtype=float)
    for i in range(0, len(indices), _BLOCK):
        block = slice(i, i + _BLOCK)
        span = np.ptp(current, axis=0)
        if min(span) < 1.0e-6:
            return None
        result[block] = movements[block] / span
        current[indices[block]] += movements[block]
    return result


_BLOCK = 16


def changes_for(mesh, pose, indices, local):
    """Selection uses the native vertex order. Each edit takes at most 16 operations."""
    moves = [
        {"type": "translate", "delta": xy.round(7).tolist(), "selection": {"indices": [int(i)]}}
        for i, xy in zip(indices, local, strict=True)
    ]
    return [
        {"target": "mesh:" + mesh, "key": pose, "operations": moves[i : i + _BLOCK]}
        for i in range(0, len(moves), _BLOCK)
    ]


async def edit(session, changes, label):
    for i in range(0, len(changes), 22):
        await apply(
            session,
            [{"operation": "rig_deform", "request": {"changes": changes[i : i + 22]}}],
            label,
        )


class Trial:
    """Disposable edits. Never alter a live project to estimate the Jacobian."""

    def __init__(self, session, folder):
        self.session = session
        self.path = Path(folder).resolve()
        self.config = copy.copy(session.cfg)
        # Probes may coexist with an editor that owns a fixed MCP port.
        if getattr(self.config, "mcp_port", 0):
            self.config.mcp_port = 0
        self.baseline = self.path / "initial.psd2live"

    async def export(self, name, changes=None, *, edits=None):
        from .psd2live_mcp import Psd2LiveMcpSession

        dest = self.path / name
        dest.mkdir()
        if changes is None and edits is None:
            project = self.baseline
            await self.session.write("project", {"path": str(project)}, op="save_as")
        else:
            project = dest / "shape.psd2live"
            async with Psd2LiveMcpSession(self.config, dest / "store") as child:
                await child.write("project", {"path": str(self.baseline)}, op="open")
                if edits is not None:
                    await apply(child, edits, "多关键形联合校准")
                else:
                    await edit(child, changes, "原生网格位移校准")
                await child.write("project", {"path": str(project)}, op="save_as")
        out = dest / "model"
        out.mkdir()
        await asyncio.to_thread(
            Psd2LiveCli(self.config).export_target, project, "vtube-studio", out
        )
        return out / "character.moc3"

    async def derivatives(self, base, probe, step=0.01):
        targets = list(base["xy"])
        frames = []
        for i, name in enumerate(("horizontal", "vertical")):
            shift = [0.0, 0.0]
            shift[i] = step
            moc = await self.export(name, probe(shift))
            measured = await asyncio.to_thread(capture, moc, targets, poses=base["poses"])
            for key in targets:
                if not np.array_equal(measured["tri"][key], base["tri"][key]):
                    raise ValueError(f"{key} 校准后网格编号变化")
            frames.append(measured["xy"])
        return {
            k: np.stack([(f[k] - v) / step for f in frames], axis=-2) for k, v in base["xy"].items()
        }
