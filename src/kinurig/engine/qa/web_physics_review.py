"""Reproduce a live-solver comparison from one delivered interactive wallpaper."""

import argparse
import fcntl
import hashlib
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

import numpy as np
from PIL import Image, ImageDraw
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

from ..wallpaper.simulation_budget import budget_web_simulation
from .native_solver import _digest
from .wallpaper_interaction import _server


def _browser(folder):
    with sync_playwright() as api, _server(folder) as (url, receipt):
        try:
            browser = api.chromium.launch(channel="chrome", args=["--enable-unsafe-swiftshader"])
        except PlaywrightError:
            browser = api.chromium.launch(args=["--enable-unsafe-swiftshader"])
        try:
            page = browser.new_page(viewport={"width": 1040, "height": 880}, device_scale_factor=1)
            responses = {}
            page.on("response", lambda r: responses.update({unquote(urlsplit(r.url).path[1:]): r}))
            page.goto(url)
            # Shortcut buttons are optional. Wait for this wallpaper's first
            # WebGL draw instead of relying on a particular interaction dock.
            page.evaluate("""async () => {
              const {P2LPlayer} = await import('./p2l.js');
              const draw = P2LPlayer.prototype.draw;
              P2LPlayer.prototype.draw = function (...args) {
                const result = draw.apply(this, args);
                if (this.gl && this.rig) {
                  window.__webPhysicsReady = true;
                  P2LPlayer.prototype.draw = draw;
                }
                return result;
              };
            }""")
            page.wait_for_function("() => window.__webPhysicsReady === true", timeout=120_000)
            page.mouse.move(570, 425)
            measured = page.evaluate("""async () => {
              const {P2LPlayer} = await import('./p2l.js');
              const raf = [], update = [], draw = []; let last, player;
              for (const [name, times] of [['update', update], ['draw', draw]]) {
                const original = P2LPlayer.prototype[name];
                P2LPlayer.prototype[name] = function (...args) {
                  player = this;
                  const start = performance.now(), value = original.apply(this, args);
                  times.push(performance.now() - start); return value;
                };
              }
              await new Promise(resolve => {
                function sample(t) {
                  if (last !== undefined) raf.push(t-last); last = t;
                  if (raf.length < 75) requestAnimationFrame(sample); else resolve();
                }
                requestAnimationFrame(sample);
              });
              const gl = player.gl, ext = gl.getExtension('WEBGL_debug_renderer_info');
              return {raf, update, draw, renderer: gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER)};
            }""")
            model = json.loads((folder / "wallpaper_config.json").read_bytes())["modelPath"]
            sha, _, _ = receipt(model, responses.get(model))
            return {
                "model_sha256": sha,
                "browser": browser.version,
                "renderer": measured["renderer"],
                "frames": len(measured["raf"]),
                "warmup_frames": 8,
                **{k + "_ms": _stats(measured[k][8:]) for k in ("raf", "update", "draw")},
            }
        finally:
            browser.close()


def _stats(values):
    return {
        label: round(float(np.percentile(values, p)), 3) for label, p in [("p50", 50), ("p95", 95)]
    }


def _curves(path, original, optimized):
    baseline = {p["mesh"]: p for p in original}
    rows = (len(optimized) + 1) // 2
    chart = Image.new("RGB", (880, 55 + rows * 150), "#202630")
    pen = ImageDraw.Draw(chart)
    pen.text((14, 7), "Vertical body impulse / return to rest", fill="white")
    pen.text(
        (14, 27),
        "Compiler tip (white)     Web tip (gold)     Web middle (teal)     Web root (lilac)",
        fill="#dddfe5",
    )
    for index, item in enumerate(optimized):
        x, y = 42 + (index % 2) * 440, 86 + (index // 2) * 150
        ours = np.array(item["recovery_curve_px"])
        theirs = np.array(baseline[item["mesh"]]["recovery_curve_px"])
        maximum = max(1.0, ours.max(), theirs[:, 2].max())
        pen.text((x, y - 22), item["layer"], fill="white")
        pen.text((x - 38, y), f"{maximum:.0f}px", fill="#d7dde4")
        pen.line((x, y, x, y + 80, x + 360, y + 80), fill="#65707a")
        pen.text((x, y + 83), "0", fill="white")
        pen.text((x + 318, y + 83), "1.5 s", fill="white")
        for data, color in [
            (theirs[:, 2], "#eaf1f3"),
            (ours[:, 2], "#ffc768"),
            (ours[:, 1], "#66c5c0"),
            (ours[:, 0], "#ba9acc"),
        ]:
            px = np.linspace(x, x + 360, len(data))
            line = [
                (round(a), round(y + 80 - 80 * b / maximum)) for a, b in zip(px, data, strict=True)
            ]
            pen.line(line, fill=color, width=2)
    chart.save(path)


def _frames(target, folders, results):
    width, height = results[0]["size"]
    rows = results[0]["shots"]
    thumb = 280
    sh = max(1, round(height * thumb / width))
    sheet = Image.new("RGB", (thumb * 3, (sh + 20) * len(rows) + 26), "#27303a")
    pen = ImageDraw.Draw(sheet)
    for i, text in enumerate(["Compiler solver", "Realtime solver", "Max channel difference x3"]):
        pen.text((thumb * i + 8, 6), text, fill="white")
    stats = []
    for i, frame in enumerate(rows):
        images = [
            np.fromfile(d / f"{frame}.rgba", np.uint8).reshape(height, width, 4).astype(float)
            for d in folders
        ]

        def matte(v, bg):
            a = v[..., 3:] / 255
            return v[..., :3] * a + bg * (1 - a)

        a, b = images
        delta = np.maximum(abs(matte(a, 0) - matte(b, 0)), abs(matte(a, 255) - matte(b, 255))).max(
            axis=2
        )
        visible = np.maximum(a[..., 3], b[..., 3]) > 12
        mask_a, mask_b = a[..., 3] > 100, b[..., 3] > 100
        stats.append(
            {
                "frame": frame,
                "foreground_pixels": int(visible.sum()),
                "mean_max_channel_error": round(float(delta[visible].mean()), 3),
                "fraction_within_24": round(float((delta[visible] <= 24).mean()), 5),
                "silhouette_iou": round(
                    float((mask_a & mask_b).sum() / max(1, (mask_a | mask_b).sum())), 5
                ),
            }
        )
        displays = [
            matte(a, 45),
            matte(b, 45),
            np.repeat(np.clip(delta[..., None] * 3, 0, 255), 3, axis=2),
        ]
        top = 26 + i * (sh + 20)
        for col, img in enumerate(displays):
            tile = Image.fromarray(img.astype(np.uint8)).resize(
                (thumb, sh), Image.Resampling.LANCZOS
            )
            sheet.paste(tile, (col * thumb, top))
        pen.text((8, top + sh + 2), f"t = {frame / 60:.2f} s", fill="white")
    sheet.save(target)
    return stats


def _measure(web, out, config, budget):
    with TemporaryDirectory(prefix="web-physics-") as tmp:
        staging = Path(tmp)
        reference = staging / "compiler"
        shutil.copytree(web, reference)
        restored = budget_web_simulation(
            reference / config["modelPath"], budget, restore_compiler=True
        )
        mesh_indices = sorted({i for s in restored["scenes"] for i in s["meshIndices"]})
        selected = staging / "meshes.json"
        selected.write_text(json.dumps(mesh_indices))
        samples, folders, browser = [], [], []
        for model, label in [(reference, "compiler"), (web, "web")]:
            run = staging / ("frames-" + label)
            run.mkdir()
            folders.append(run)
            native = subprocess.run(
                ["node", Path(__file__).with_name("web_physics.cjs"), model, selected, run],
                check=True,
                capture_output=True,
                text=True,
                timeout=1800,
            )
            samples.append(json.loads(native.stdout))
            browser.append(_browser(model))
            if samples[-1]["sha256"] != browser[-1]["model_sha256"]:
                raise ValueError("Native and browser measurements used different models")
        ref, tuned = samples
        if ref["runtime_sha256"] != tuned["runtime_sha256"] or ref["parts"] != tuned["parts"]:
            raise ValueError("The models do not share a runtime and mesh correspondence")
        geometry = {}
        distances = []
        for i, part in enumerate(tuned["parts"]):
            matched = [
                np.array([f[i] for f in sample["sampled"]]).reshape(-1, 2) for sample in samples
            ]
            d = np.linalg.norm(matched[0] - matched[1], axis=1)
            distances.append(d)
            geometry[part["layer"]] = {"mean": round(float(d.mean()), 3), **_stats(d)}
        combined = np.concatenate(distances)
        frames = _frames(out / "web-physics.png", folders, samples)
        _curves(out / "web-physics-curves.png", ref["curves"], tuned["curves"])
        report = {
            "status": "measured",
            "model_sha256": tuned["sha256"],
            "compiler_model_sha256": ref["sha256"],
            "runtime_sha256": tuned["runtime_sha256"],
            "canvas": tuned["canvas"],
            "solver_budget": budget,
            "browser": dict(zip(("compiler", "web"), browser, strict=True)),
            "solver_step_ms": {
                k: _stats(v["nativeMs"]) for k, v in zip(("compiler", "web"), samples, strict=True)
            },
            "motion": {
                "hz": 60,
                "settle_frames": 90,
                "formula": "amplitude * sin(angular_frequency * seconds_after_settling)",
                "amplitude_and_angular_frequency": {
                    "ParamAngleX": [24, 1.6],
                    "ParamAngleY": [13, 1.3],
                    "ParamBodyAngleX": [4, 1.6],
                    "ParamBodyAngleY": [5, 2.15],
                    "ParamBodyAngleZ": [4, 0.85],
                },
            },
            "mesh_error_in_source_pixels": {
                "samples": len(combined),
                "mean": round(float(combined.mean()), 3),
                **_stats(combined),
                "layers": geometry,
            },
            "matched_frames": frames,
            "image_size": tuned["size"],
            "recovery_input": {
                "parameter": "ParamBodyAngleY",
                "amplitude": -10,
                "pulse_frames": 16,
                "recovery_frames": 90,
                "hz": 60,
                "bands": ["root", "middle", "tip"],
            },
            "recovery": {"compiler": ref["curves"], "web": tuned["curves"]},
        }
    return report


def _fingerprint(web, out):
    script = Path(__file__)
    sources = [
        script,
        script.with_name("web_physics.cjs"),
        script.parents[1] / "rigging/drapery_response.cjs",
        script.parents[1] / "wallpaper/simulation_budget.py",
    ]
    sources.extend(
        sorted(
            f
            for f in web.rglob("*")
            if f.is_file()
            and not f.is_relative_to(out)
            and f.suffix.lower()
            in {".p2lrt", ".wasm", ".html", ".js", ".css", ".json", ".png", ".webp", ".mp4"}
        )
    )
    entries = [
        (p.relative_to(web).as_posix() if p.is_relative_to(web) else p.name, _digest(p))
        for p in sources
    ]
    machine = (platform.system(), platform.release(), platform.machine(), platform.node())
    return hashlib.sha256(json.dumps([entries, machine]).encode()).hexdigest()


def review_web_physics(web, out, *, refresh=False):
    web, out = Path(web).resolve(), Path(out).resolve()
    if web.is_relative_to(out):
        raise ValueError("Choose a QA directory separate from the runtime assets")
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((web / "wallpaper_config.json").read_bytes())
    relative_model = Path(config["modelPath"])
    if relative_model.is_absolute() or not (web / relative_model).resolve().is_relative_to(web):
        raise ValueError("Simulation review requires a model inside the wallpaper package")
    budget = config.get("simulationBudget") or {}
    if budget.get("status") != "budgeted":
        raise ValueError("This Web export does not have an adjusted live simulation")
    key = _fingerprint(web, out)
    lock_dir = (
        Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "kinurig/qa/web-physics"
    )
    lock_dir.mkdir(parents=True, exist_ok=True)
    report_file = out / "web-physics.json"
    with (lock_dir / (key + ".lock")).open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if report_file.is_file() and not refresh:
            cached = json.loads(report_file.read_bytes())
            evidence = cached.get("evidence_sha256", {})
            if (
                cached.get("inputs_sha256") == key
                and set(evidence) == {"web-physics.png", "web-physics-curves.png"}
                and all(
                    (out / name).is_file() and _digest(out / name) == sha
                    for name, sha in evidence.items()
                )
            ):
                return cached
        with TemporaryDirectory(dir=out) as temp:
            staged = Path(temp)
            report = _measure(web, staged, config, budget)
            if _fingerprint(web, out) != key:
                raise ValueError("Runtime assets changed while measuring live physics")
            report["inputs_sha256"] = key
            report["evidence_sha256"] = {p.name: _digest(p) for p in sorted(staged.glob("*.png"))}
            for name in report["evidence_sha256"]:
                (staged / name).replace(out / name)
            temp_report = staged / report_file.name
            temp_report.write_text(json.dumps(report, indent=2, ensure_ascii=False))
            temp_report.replace(report_file)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("web", type=Path)
    parser.add_argument("qa", type=Path)
    parser.add_argument(
        "--refresh", action="store_true", help="Repeat the live timing on this machine"
    )
    args = parser.parse_args()
    result = review_web_physics(args.web, args.qa, refresh=args.refresh)
    print(json.dumps(result["browser"], ensure_ascii=False))
