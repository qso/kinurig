"""Rehearse exported actions through the workbench player at 60 Hz.

Use the delivered motion files, the runtime's idle transition and physics.
Each action starts from the same warmed neutral pose in a fresh player.
A trajectory made by setting parameters directly cannot prove the clip plays.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np
from playwright.sync_api import Error as BrowserError
from playwright.sync_api import sync_playwright

from ..config import load_config
from . import binding_review
from .native_comparison import _native_folder
from .native_motion import _named, _open_player, _play

_HZ = 60
_TAIL = 36
_WARMUP = """
()=>{
  stepFrame({frame:-60,view:"model",drive:{}});
  for(let frame=-59;frame<0;frame++)stepFrame({frame,drive:{}});
  const {params}=inspectModel();
  const read=()=>params.map((_,i)=>subject.getParameterValueByIndex(i));
  window.playFrames=(count)=>{
    const history=[];
    for(let frame=0;frame<count;frame++) {
      stepFrame({frame,drive:{}});
      sampleTriangles();
      history.push(read());
    }
    return history;
  };
  return {params,rest:read()};
}
"""


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extent(signal, neutral, end):
    """Describe actual excursion and timing, unaffected by the idle tail."""
    y = signal[:end]
    motion = np.abs(y - neutral)
    peak = int(np.argmax(motion))
    return {
        "min": round(float(y.min()), 5),
        "max": round(float(y.max()), 5),
        "peak_frame": peak,
        "onset_frame": int(np.argmax(motion >= motion[peak] * 0.1)),
        "last_step": round(float(np.max(np.abs(np.diff(signal[end - 1 :])))), 5),
    }


def _sample(browser, folder, catalog, clip):
    page = _open_player(browser, folder, 320, track_surfaces=True)
    spec = catalog.get("bindingReview")
    path = folder / clip["path"]
    obj = json.loads(path.read_text(encoding="utf-8-sig"))
    authored = {c["Id"] for c in obj["Curves"] if c["Target"] == "Parameter"}
    end = math.ceil(clip["seconds"] * _HZ)
    if not (0 < end <= _HZ * 90):
        page.close()
        raise ValueError("预设动作时长超出审片范围")
    try:
        if spec:
            page.evaluate(binding_review.INSTALL, spec)
        meta = page.evaluate(_WARMUP)
        _play(page, clip)
        data = np.asarray(page.evaluate("n=>playFrames(n)", end + _TAIL), float)
        geometry = page.evaluate("meshReport()")
        joints = (
            binding_review.summarize(
                spec, page.evaluate("reviewBindings()"), [folder / f for f in catalog["textures"]]
            )
            if spec
            else {}
        )
    finally:
        page.close()
    if not np.isfinite(data).all() or geometry["sample_count"] != len(data):
        raise ValueError("动作采样不完整或存在无效坐标")
    measured = {
        k: _extent(data[:, i], meta["rest"][i], end)
        for i, k in enumerate(meta["params"])
        if np.max(abs(data[:end, i] - meta["rest"][i])) > 1.0e-4
    }
    folds = {key: row for key, row in geometry["meshes"].items() if row["flip_frames"]}
    faults = list(joints.get("issues", ()))
    for key, fold in folds.items():
        worst = fold["worst_fold"]
        if worst["area_px2"] >= 0.5:
            faults.append(
                f"{key} 第 {worst['frame'] + 1} 帧出现 {worst['area_px2']:.2f} 平方像素翻面"
            )
    if authored and not authored.intersection(measured):
        faults.append("实际动作中没有任何声明的参数发生变化")
    return {
        "id": clip["id"],
        "name": clip["name"],
        "sha256": _sha(path),
        "duration_s": clip["seconds"],
        "samples": len(data),
        "parameters": {k: v for k, v in measured.items() if k in authored},
        "missing": sorted(authored.difference(meta["params"])),
        "unmoved": sorted(authored.intersection(meta["params"]).difference(measured)),
        "tested_triangles": sum(row["tested"] for row in geometry["meshes"].values()),
        "folds": folds,
        "binding": joints,
        "issues": faults,
    }


def rehearse(folder, names=None, *, follow=None):
    """Accept a staged native view. Only explicit names are required to exist."""
    catalog = json.loads((folder / "cubism-view.json").read_bytes())
    if names:
        clips = [_named(catalog, "clips", name) for name in names]
    else:
        clips = list(catalog["clips"])
    if not clips:
        return {"status": "not_measured", "reason": "no_clips"}
    hashes = {k: _sha(folder / catalog[k]) for k in ("moc", "physics") if catalog.get(k)}
    with sync_playwright() as pw:
        opts = {"args": ["--enable-unsafe-swiftshader"]}
        try:
            browser = pw.chromium.launch(channel="chrome", **opts)
        except BrowserError:
            browser = pw.chromium.launch(**opts)
        try:
            from .ear_motion import inspect_mounts

            mounts = inspect_mounts(browser, folder, follow or {})
            records = [_sample(browser, folder, catalog, clip) for clip in clips]
        finally:
            browser.close()
    issues = [f"{row['name']} · {issue}" for row in records for issue in row["issues"]]
    issues.extend(mounts.get("issues", []))
    return {
        "ear_motion": mounts,
        "status": "review" if issues else "pass",
        "issues": issues,
        "hz": _HZ,
        "tail_frames": _TAIL,
        "sha256": hashes,
        "samples": sum(row["samples"] for row in records),
        "coverage": "Neutral opacity > .035 and triangle area >= .5 px². All inversions listed. A flipped area >= .5 px² triggers review.",
        "clips": records,
    }


def audit_delivery(root, config, expected):
    """Read the actual package again, including hotkey-only idle clips."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = _native_folder(config, root.resolve(), Path(tmp))
        job = json.loads((root / "job.json").read_bytes())
        follow = job.get("rig_features", {}).get("material_motion", {}).get("follow_through", {})
        result = rehearse(folder, follow=follow)
    if result["status"] != "not_measured":
        available = {row["name"] for row in result["clips"]}
        for name in expected:
            if name not in available:
                result["issues"].append(f"直播包缺少预设动作 {name}")
        if result["issues"]:
            result["status"] = "review"
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("job", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--clip", action="append", help="动作原名或 ID，可重复指定")
    args = cli.parse_args()
    if args.out.suffix != ".json":
        cli.error("审片记录需使用 .json 后缀")
    with tempfile.TemporaryDirectory() as tmp:
        folder = _native_folder(load_config(), args.job.resolve(), Path(tmp))
        result = rehearse(folder, args.clip)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(args.out, result["status"], result.get("samples"), result.get("issues", []))


if __name__ == "__main__":
    main()
