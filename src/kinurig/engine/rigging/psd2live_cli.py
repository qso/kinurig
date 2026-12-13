"""Run the installed compiler as an external process."""

import json
import subprocess
from pathlib import Path


class Psd2LiveCli:
    def __init__(self, cfg):
        self.cfg = cfg
        self.binary = Path(cfg.psd2live_bin).expanduser().resolve()

    def invoke(self, *args):
        p = subprocess.run(
            [self.binary, *map(str, args)],
            check=False,
            capture_output=True,
            text=True,
            timeout=1800,
        )
        if p.returncode:
            raise RuntimeError((p.stderr or p.stdout)[-2000:])
        return p.stdout

    def bake_idle_physics(self, project_path, out_baked_project, clip="Idle"):
        self.invoke(
            "animation",
            "bake-physics",
            project_path,
            clip,
            out_baked_project,
            self.cfg.physics_bake_fps,
            self.cfg.physics_bake_tail_seconds,
        )
        return out_baked_project

    def export_target(self, project_path, target, output_dir, name="character", options=None):
        args = ["export", project_path, "--target", target, "--output", output_dir, "--name", name]
        for key, value in (options or {}).items():
            args.extend(["--set", f"{key}={value}"])
        self.invoke(*args)
        report = json.loads((output_dir / f"{name}.{target}.report.json").read_text())
        if not report["files"] or not all(
            (output_dir / file).is_file() for file in report["files"]
        ):
            raise RuntimeError(f"Incomplete {target} export")
        return report["losses"]
