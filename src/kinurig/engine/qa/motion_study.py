"""Stage a fully exported rehearsal beside the accepted project, without promoting it."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .body_stance import measure_body_stance, measure_turn_response
from .eye_spacing import measure_eye_spacing

SOURCE = "01_editable_sources"
WEB = "02_interactive_wallpaper"
VTS = "04_vtube_studio"


def _sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fingerprint(root):
    files = [
        root / SOURCE / "character.psd2live",
        root / SOURCE / "layout_manifest.json",
        root / WEB / "character.p2lrt",
        root / VTS / "character.moc3",
        root / VTS / "character.physics3.json",
    ]
    identity = []
    for path in files:
        stat = path.stat()
        identity.append([path.name, stat.st_size, stat.st_mtime_ns])
    return identity


def _pack(folder, target):
    with ZipFile(target, "x", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for p in sorted(folder.rglob("*")):
            if p.is_file() and not p.is_symlink() and not p.name.startswith("."):
                archive.write(p, p.relative_to(folder.parent))


def stage(root, candidate):
    """Require matching artwork and verify measurements on the exact runtime being published."""
    target = root / "qa/motion-study"
    if target.exists():
        raise FileExistsError(target)
    identity = fingerprint(root)
    for file in ("character.psd", "layout_manifest.json"):
        if _sha(root / SOURCE / file) != _sha(candidate / SOURCE / file):
            raise ValueError(f"运动修订的原画或分层不一致 {file}")
    web = candidate / WEB
    native = candidate / "qa/native-view"
    for asset, name in [
        ("character.moc3", "character.moc3"),
        ("physics.physics3.json", "character.physics3.json"),
    ]:
        if _sha(native / "model" / asset) != _sha(candidate / VTS / name):
            raise ValueError(f"原生预览与直播包不一致 {name}")
    for path in ("character.psd2live", "cubism/character.cmo3", "cubism/character.can3"):
        if not (candidate / SOURCE / path).stat().st_size:
            raise ValueError(f"缺少可编辑工程 {path}")
    reports = {
        "body-stance": measure_body_stance(web),
        "turn-response": measure_turn_response(web),
        "eye-spacing": measure_eye_spacing(web),
    }
    for name, result in reports.items():
        if result["status"] != "pass":
            raise ValueError(f"{name} 需要复核 {result['status']}")
    reports["baseline-turn"] = measure_turn_response(root / WEB)
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".motion-") as temp:
        out = Path(temp) / "motion-study"
        out.mkdir()
        shutil.copytree(web, out / "web")
        shutil.copytree(native, out / "native")
        shutil.copyfile(candidate / "layers.json", out / "layers.json")
        paint_report = candidate / "paint-report.json"
        if paint_report.is_file():
            paint = json.loads(paint_report.read_bytes())
            if paint["project_sha256"] != _sha(candidate / SOURCE / "character.psd2live"):
                raise ValueError("修图记录与可编辑工程不一致")
            shutil.copyfile(paint_report, out / paint_report.name)
        for key, value in reports.items():
            (out / f"{key}.json").write_text(json.dumps(value, ensure_ascii=False, indent=2))
        for folder, filename in [(VTS, "vtube"), (WEB, "web"), (SOURCE, "sources")]:
            _pack(candidate / folder, out / f"{filename}.zip")
        if fingerprint(root) != identity:
            raise ValueError("验收期间原工程已变化")
        metadata = {"source": identity, "model_sha256": reports["turn-response"]["model_sha256"]}
        (out / "revision.json").write_text(json.dumps(metadata))
        out.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(stage(args.project, args.candidate))
