"""Resolve the 8.3.1 production toolchain without invoking the image service."""

import hashlib
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from ..engine.artprep import portrait_detail as sr
from ..engine.config import binary_path, load_config, resolve_gemini_api_key
from ..engine.cubism_view.runtime import runtime_cache
from .store import check


@lru_cache(maxsize=4)
def _can_infer(path, stamp):
    try:
        return (
            subprocess.run(
                [path, "-I", "-c", "import torch, numpy"],
                timeout=35,
                stderr=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                env={k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"},
            ).returncode
            == 0
        )
    except (OSError, subprocess.SubprocessError):
        return False


@lru_cache(maxsize=4)
def _can_encode(path, stamp):
    """The action-preview stage needs an actual H.264 encoder."""
    try:
        result = subprocess.run(
            [path, "-hide_banner", "-encoders"],
            timeout=10,
            capture_output=True,
            env={k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"},
        )
        return result.returncode == 0 and b"libx264" in result.stdout.split()
    except (OSError, subprocess.SubprocessError):
        return False


def _browser():
    if Path(
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    ).is_file() or shutil.which("google-chrome"):
        return True
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        return Path(pw.chromium.executable_path).is_file()


def capabilities():
    cfg = load_config()
    model = cfg.providers.nano_banana3
    native = cfg.routing.portrait_detail == "native"
    executable = binary_path()
    images = bool((resolve_gemini_api_key(model) or "").strip())
    weights = sr.weights_path()
    worker = sr._worker()
    verified = (
        not native
        and weights.is_file()
        and weights.stat().st_size < 16_000_000
        and hashlib.sha256(weights.read_bytes()).hexdigest() == sr.SHA256
    )
    torch = not native and worker.is_file() and _can_infer(str(worker), worker.stat().st_mtime_ns)
    ffmpeg = shutil.which("ffmpeg")
    caps = dict(
        provider=model.model,
        images=images,
        weights=verified,
        torch=torch,
        portrait_mode=cfg.routing.portrait_detail,
        portrait=verified and torch,
        compiler=executable.is_file() and os.access(executable, os.X_OK),
        sdk=all((runtime_cache() / name).is_file() for name in ("framework.js", "core.js")),
        node=bool(shutil.which("node")),
        browser=_browser(),
        ffmpeg=bool(ffmpeg and _can_encode(ffmpeg, Path(ffmpeg).stat().st_mtime_ns)),
    )
    caps["cutting"] = caps["images"] and (native or caps["portrait"])
    caps["binding"] = all(caps[key] for key in ("compiler", "sdk", "node", "browser", "ffmpeg"))
    caps["missing"] = [
        key
        for key in ("images", "weights", "torch", "compiler", "sdk", "node", "browser", "ffmpeg")
        if not caps[key] and not (native and key in {"weights", "torch"})
    ]
    caps["ready"] = not caps["missing"]
    return caps


def require(kind):
    if kind not in {"draw", "cut", "build", "auto"}:
        return
    caps = capabilities()
    if kind in {"draw", "cut", "auto"}:
        check(caps["images"], "no_images")
    if kind in {"cut", "auto"}:
        check(caps["cutting"], "no_portrait")
    if kind in {"build", "auto"}:
        check(caps["ffmpeg"], "no_encoder")
        check(caps["binding"], "no_compiler")
