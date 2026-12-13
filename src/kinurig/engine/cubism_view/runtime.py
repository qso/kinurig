"""Install the separate, local Cubism viewer SDK when a native model is imported."""

import hashlib
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ASSETS = Path(__file__).parent
SDK = "CubismSdkForWeb-5-r.4"
DIGEST = "d78904d908bd232b800219e01732e4ea2f0562b5e9f35a2670742a1c16d22942"
URL = f"https://cubism.live2d.com/sdk-web/bin/{SDK}.zip"
ESBUILD = "0.25.12"


def runtime_cache():
    bridge = ASSETS / "exports.ts"
    key = hashlib.sha256(bridge.read_bytes() + DIGEST.encode() + ESBUILD.encode()).hexdigest()[:16]
    from ..config import project_root

    return project_root() / "runtime" / key


def prepare_runtime(destination, sdk_zip=None):
    # A stored build can be reused offline. Changing the bridge invalidates it.
    bridge = ASSETS / "exports.ts"
    cache = runtime_cache()
    if not cache.is_dir() and not sdk_zip:
        raise ValueError("Run kinurig setup --sdk-zip PATH before native binding")
    if not cache.is_dir():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache.parent) as folder:
            tmp = Path(folder)
            archive = sdk_zip or tmp / "sdk.zip"
            if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGEST:
                raise ValueError(f"Cubism SDK 校验失败，需要官方 {SDK}.zip")
            with zipfile.ZipFile(archive) as official:
                # The complete archive has been matched against the pinned official SDK.
                for entry in official.namelist():
                    if entry.startswith((f"{SDK}/Framework/", f"{SDK}/Core/")):
                        official.extract(entry, tmp)
                official.extract(f"{SDK}/LICENSE.md", tmp)
            src = tmp / SDK
            out = tmp / "runtime"
            out.mkdir()
            shutil.copyfile(bridge, src / "exports.ts")
            compiler = shutil.which("esbuild")
            if (
                compiler
                and subprocess.check_output([compiler, "--version"], text=True).strip() == ESBUILD
            ):
                command = [compiler]
            elif shutil.which("npx"):
                command = [
                    "npx",
                    "--registry=https://registry.npmjs.org",
                    "--yes",
                    f"esbuild@{ESBUILD}",
                ]
            else:
                raise ValueError(f"首次安装 Cubism 试玩需要 npx 或 esbuild {ESBUILD}")
            subprocess.run(
                [
                    *command,
                    "exports.ts",
                    "--bundle",
                    "--minify",
                    "--global-name=CubismStudioSDK",
                    "--format=iife",
                    "--platform=browser",
                    f"--outfile={out / 'framework.js'}",
                ],
                cwd=src,
                check=True,
                timeout=160,
            )
            shutil.copyfile(src / "Core/live2dcubismcore.min.js", out / "core.js")
            for sub, name in [("Core", "Core"), ("Framework", "Framework"), ("", "SDK")]:
                shutil.copyfile(src / sub / "LICENSE.md", out / f"LICENSE-{name}.md")
            try:
                out.rename(cache)
            except OSError:
                if not cache.is_dir():
                    raise
    shutil.copytree(cache, destination, copy_function=shutil.copy2)
