"""Run the exported P2L eye-spacing diagnostic without a browser or Node packages."""

import subprocess
from pathlib import Path

from .native_solver import sample_native


def runtime_folder(root: Path):
    web = root / "02_interactive_wallpaper"
    return web if (web / "wallpaper_config.json").is_file() else root / "qa/runtime"


def measure_eye_spacing(web: Path) -> dict:
    if not (web / "wallpaper_config.json").is_file():
        return {"status": "not_measured", "reason": "此项目未导出实时壁纸"}
    script = Path(__file__).with_suffix(".cjs")
    try:
        return sample_native(
            web,
            script,
            depends=(script.with_name("part_isolation.cjs"),),
            config_keys=("motionProfile", "partControls"),
        )
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        reason = (getattr(exc, "stderr", None) or str(exc)).strip()[:400]
        return {"status": "not_measured", "reason": reason}
