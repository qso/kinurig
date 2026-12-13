"""Run a complete native pose sweep, allowing time for dense rigs that keep advancing."""

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


def _digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _run(command, model_sha256):
    # Check forward progress in solver steps. Number/size of texture pages does
    # not predict the time needed to solve the underlying deformers and cloth.
    with tempfile.TemporaryDirectory() as temp:
        progress = Path(temp) / "steps"
        progress.touch()
        started = last_step = time.monotonic()
        observed = 0
        with subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env={**os.environ, "LIVE2D_QA_PROGRESS_FILE": str(progress)},
        ) as process:
            try:
                while True:
                    try:
                        stdout, stderr = process.communicate(timeout=5)
                        break
                    except subprocess.TimeoutExpired:
                        now = time.monotonic()
                        steps = progress.stat().st_size
                        if steps != observed:
                            observed, last_step = steps, now
                        if now - last_step > 90 or now - started > 1800:
                            raise TimeoutError(
                                f"{Path(command[1]).name} stopped after {steps} solver windows, "
                                f"{now - last_step:.0f}s since progress, {now - started:.0f}s total"
                            ) from None
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command, stdout, stderr)
        result = json.loads(stdout)
        if result.get("model_sha256", model_sha256) != model_sha256:
            raise ValueError("测量过程中运行模型已更换，当前证据已过期")
        result["model_sha256"] = model_sha256
        result["solver_windows"] = progress.stat().st_size
        result["solver_elapsed_seconds"] = round(time.monotonic() - started, 2)
        return result


def sample_native(web: Path, script: Path, *, args=(), depends=(), config_keys=(), input_files=()):
    """Only reuse identical model, WASM, sampler, arguments and relevant runtime settings."""
    config_path = web / "wallpaper_config.json"
    cfg = json.loads(config_path.read_bytes()) if config_path.is_file() else {}
    model_sha = _digest(web / cfg.get("modelPath", "character.p2lrt"))
    key = json.dumps(
        [
            model_sha,
            _digest(web / "p2l_runtime.wasm"),
            *(_digest(s) for s in (script, *depends)),
            args,
            {k: cfg.get(k) for k in config_keys},
            *(_digest(path) for path in input_files),
        ],
        sort_keys=True,
    )
    cache_root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    cache = cache_root / "kinurig/qa" / script.stem
    target = cache / (hashlib.sha256(key.encode()).hexdigest() + ".json")
    node = shutil.which("node")
    if not node:
        raise FileNotFoundError("当前环境没有 Node.js")
    command = [node, script, web, *args, *input_files]
    try:
        cache.mkdir(parents=True, exist_ok=True)
        lock = target.with_suffix(".lock").open("a+")
    except OSError:
        return _run(command, model_sha)
    with lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.is_file():
            try:
                cached = json.loads(target.read_bytes())
                if (
                    isinstance(cached, dict)
                    and cached.get("model_sha256") == model_sha
                    and (cached.get("solver_windows") or cached.get("status") == "not_applicable")
                ):
                    return cached
            except (ValueError, KeyError, OSError):
                pass
        result = _run(command, model_sha)
        if result.get("status") in {"pass", "review", "measured", "not_applicable"}:
            # An interrupted build leaves at most an unused temporary file.
            try:
                with tempfile.NamedTemporaryFile(dir=cache, delete=False) as handle:
                    handle.write(json.dumps(result, ensure_ascii=False).encode())
                Path(handle.name).replace(target)
            except OSError:
                pass  # A full or read-only cache does not invalidate actual measurements.
        return result
