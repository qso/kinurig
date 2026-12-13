"""Assemble the emitted MIT runtime and independent scene assets."""

import html
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .pendulums import polish_wallpaper_physics
from .simulation_budget import budget_web_simulation

CURSOR_TRACKING = {
    "calm": {
        "lookX": 0.38,
        "lookY": 0.34,
        "eyeX": 0.70,
        "eyeY": 0.63,
        "bodyX": 2,
        "bodyY": 1.5,
        "bodyZ": 1.8,
        "lean": 0.16,
    },
    "lively": {
        "lookX": 0.72,
        "lookY": 0.65,
        "eyeX": 0.95,
        "eyeY": 0.90,
        "bodyX": 4.0,
        "bodyY": 3.0,
        "bodyZ": 4.0,
        "lean": 0.28,
    },
    "dancer": {
        "lookX": 0.80,
        "lookY": 0.72,
        "eyeX": 1.0,
        "eyeY": 0.94,
        "bodyX": 6.8,
        "bodyY": 6.7,
        "bodyZ": 2.4,
        "lean": -0.08,
    },
}


def wallpaper_templates():
    installed = Path(__file__).resolve().parents[1] / "resources/wallpaper_web"
    return (
        installed
        if installed.is_dir()
        else Path(__file__).resolve().parents[3] / "templates/wallpaper_web"
    )


def refresh_wallpaper_shell(out_dir, *, title=None, template_dir=None):
    """Install the standalone player UI over an existing MIT export, preserving its model and scene."""
    out_dir = Path(out_dir)
    template_dir = Path(template_dir or wallpaper_templates())
    if title is None:
        project = out_dir / "project.json"
        title = (
            json.loads(project.read_text()).get("title", "Live2D")
            if project.is_file()
            else "Live2D"
        )
    # Upload dependencies before the new entry point. The Studio can be serving this directory.
    for name in (
        "performance.js",
        "body-controls.js",
        "framing.js",
        "controls.css",
        "LICENSE-runtime.txt",
        "wallpaper.js",
        "index.html",
    ):
        src = template_dir / name
        if not src.is_file() and name in {
            "performance.js",
            "body-controls.js",
            "controls.css",
            "framing.js",
        }:
            src = wallpaper_templates() / name
        if name == "index.html":
            content = src.read_text().replace("__WALLPAPER_TITLE__", html.escape(title)).encode()
        else:
            content = src.read_bytes()
        dest = out_dir / name
        if dest.is_file() and dest.read_bytes() == content:
            continue
        with TemporaryDirectory(prefix=".wallpaper-", dir=out_dir) as staging:
            temp = Path(staging) / name
            temp.write_bytes(content)
            shutil.copymode(src, temp)
            temp.replace(dest)
    return out_dir


def compose_interactive_wallpaper(
    psd2live_web_dir,
    scene_layers,
    out_dir,
    title="Live2D",
    template_dir=None,
    controls=None,
    base_color="#0d1018",
    particles=False,
    motion_profile="calm",
    pose_packs=None,
):
    if motion_profile not in CURSOR_TRACKING:
        raise ValueError(f"未知动作档位 {motion_profile}")
    if template_dir is None:
        template_dir = wallpaper_templates()
    psd2live_web_dir, out_dir = Path(psd2live_web_dir), Path(out_dir)
    if psd2live_web_dir.resolve() != out_dir.resolve():
        shutil.copytree(psd2live_web_dir, out_dir, dirs_exist_ok=True)
    config_path = out_dir / "wallpaper_config.json"
    try:
        previous = json.loads(config_path.read_bytes()).get("simulationBudget")
    except (FileNotFoundError, json.JSONDecodeError, AttributeError):
        previous = None
    response = polish_wallpaper_physics(out_dir / "character.p2lrt")
    physics = budget_web_simulation(
        out_dir / "character.p2lrt", previous if isinstance(previous, dict) else None
    )
    layers = []
    for idx, layer in enumerate(scene_layers):
        src = Path(layer.path)
        path = f"assets/scene-{idx}{src.suffix.lower()}"
        (out_dir / "assets").mkdir(exist_ok=True)
        shutil.copyfile(src, out_dir / path)
        layers.append(dict(layer.model_dump(), path=path))
    config = {
        "modelPath": "character.p2lrt",
        "pendulumCalibration": response,
        "sceneLayers": layers,
        "partControls": controls or [],
        "posePacks": {
            name: {
                k: v
                for k, v in pack.items()
                if k
                in {
                    "pose",
                    "expression",
                    "motion",
                    "label",
                    "side",
                    "key",
                    "motion_key",
                    "motion_label",
                }
            }
            for name, pack in (pose_packs or {}).items()
        },
        "motionProfile": motion_profile,
        "cursorTracking": CURSOR_TRACKING[motion_profile],
        "baseColor": base_color,
        "particles": bool(particles),
    }
    if physics:
        config["simulationBudget"] = physics
    if motion_profile == "dancer" and (out_dir / "p2l_runtime.wasm").is_file():
        from ..qa.native_solver import sample_native

        frame = sample_native(out_dir, Path(__file__).with_name("motion_frame.cjs"))
        config["performanceFrame"] = {
            k: frame[k] for k in ("model_sha256", "bounds", "neutral_bounds", "clips", "samples")
        }
    refresh_wallpaper_shell(out_dir, title=title, template_dir=template_dir)
    project = json.loads((template_dir / "project.json.template").read_text())
    project["title"] = title
    project["general"]["properties"]["particles_enabled"]["value"] = bool(particles)
    with TemporaryDirectory(dir=out_dir) as staging:
        for path, data in [(config_path, config), (out_dir / "project.json", project)]:
            draft = Path(staging) / path.name
            draft.write_text(json.dumps(data, ensure_ascii=False, indent=2))
            draft.replace(path)
    return out_dir
