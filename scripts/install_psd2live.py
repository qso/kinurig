"""Install a pinned standalone PSD2Live release, without system-wide changes."""

import hashlib
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from kinurig.engine.config import (
    COMPILER_VERSION,
    binary_path,
    compiler_directory,
    compiler_platform,
    managed_compiler,
)

# Official v3.9.1 release assets. Update these together with COMPILER_VERSION.
URL = "https://github.com/tsunehimatoi/psd2live/releases/download"
ASSETS = {
    "darwin-arm64": (
        "macos-arm64.dmg",
        "3a5087d46f9a4cd71914bca813b990d4b2965d4f758d2f9de437f12f32663d03",
    ),
    "darwin-x86_64": (
        "macos-x86_64.dmg",
        "8bbbc2c72140c1fed202ce4b17e1ed8bcae0c94670e87be78c00174dfecb3087",
    ),
    "linux-x86_64": (
        "linux-x64.tar.gz",
        "102aaa8d3c26d73adacfe9b43cf820d6ca00011bb453aa4c5e11b39e3bb1d8c3",
    ),
    "linux-arm64": (
        "linux-arm64.tar.gz",
        "75b28e361cdfc0d7afc83f3bf866334a698bd7f2b5fed0ba430b41d9f5764cfc",
    ),
}


def unpack(archive: Path, target: Path) -> None:
    if archive.suffix == ".dmg":
        mount = archive.parent / "volume"
        mount.mkdir()
        subprocess.run(
            ["hdiutil", "attach", "-readonly", "-nobrowse", "-mountpoint", mount, archive],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            check=True,
        )
        try:
            subprocess.run(["ditto", mount / "PSD2Live.app", target / "PSD2Live.app"], check=True)
        finally:
            subprocess.run(["hdiutil", "detach", mount], check=True)
    else:
        with tarfile.open(archive, "r:gz") as bundle:
            bundle.extractall(target, filter="data")


def install() -> None:
    existing = binary_path()
    if existing.is_file() and os.access(existing, os.X_OK):
        print("Reusing the existing PSD2Live executable.")
        return
    if os.environ.get("KINURIG_PSD2LIVE"):
        raise SystemExit(
            "KINURIG_PSD2LIVE is not executable. Correct it or unset it to enable setup."
        )
    asset = ASSETS.get(compiler_platform())
    if not asset:
        raise SystemExit(
            "Install PSD2Live separately and point KINURIG_PSD2LIVE at its executable."
        )
    suffix, expected = asset
    filename = f"PSD2Live-{COMPILER_VERSION}-{suffix}"
    executable = managed_compiler()
    target = compiler_directory()
    if target.exists():
        raise SystemExit(
            "Incomplete PSD2Live installation. Check the tools directory or set KINURIG_PSD2LIVE."
        )
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        archive = Path(tmp) / filename
        local = os.environ.get("KINURIG_PSD2LIVE_ARCHIVE")
        if local:
            shutil.copyfile(Path(local).expanduser(), archive)
        else:
            print(f"Installing {filename} from the official release (~200 MB).", flush=True)
            subprocess.run(
                [
                    "curl",
                    "--disable",
                    "--fail",
                    "--location",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--connect-timeout",
                    "20",
                    "--max-time",
                    "1200",
                    "--retry",
                    "2",
                    "--silent",
                    "--show-error",
                    "-o",
                    archive,
                    f"{URL}/v{COMPILER_VERSION}/{filename}",
                ],
                check=True,
            )
        with archive.open("rb") as file:
            actual = hashlib.file_digest(file, "sha256").hexdigest()
        if actual != expected:
            raise SystemExit(f"Invalid SHA-256 for {filename}. No files installed.")
        staged = Path(tmp) / "staged"
        staged.mkdir()
        unpack(archive, staged)
        entry = staged / executable.relative_to(target)
        if not (
            entry.resolve().is_relative_to(staged.resolve())
            and entry.is_file()
            and os.access(entry, os.X_OK)
        ):
            raise SystemExit(
                "The official package did not contain the expected PSD2Live executable."
            )
        staged.rename(target)
    print(f"Installed PSD2Live {COMPILER_VERSION} in the local KinuRig library.")


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.pop("GEMINI_API_KEY", None)
    try:
        install()
    except (subprocess.CalledProcessError, OSError, tarfile.TarError) as exc:
        raise SystemExit(
            f"PSD2Live setup failed ({type(exc).__name__}). Check the release or set KINURIG_PSD2LIVE."
        ) from None
