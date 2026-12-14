#!/usr/bin/env bash
# Set up public dependencies without writing credentials or accepting SDK terms.
set -euo pipefail
umask 077
unset GEMINI_API_KEY UV_PROJECT_ENVIRONMENT PYTHONPATH PYTHONHOME VIRTUAL_ENV
if [[ $# -gt 1 ]]; then
    echo 'Usage: bash scripts/bootstrap.sh [/path/to/CubismSdkForWeb-5-r.4.zip]' >&2
    exit 64
fi
sdk="${1:-${KINURIG_SDK_ZIP:-}}"
if [[ -z "$sdk" && -f "$HOME/Downloads/CubismSdkForWeb-5-r.4.zip" ]]; then
    sdk="$HOME/Downloads/CubismSdkForWeb-5-r.4.zip"
fi
if [[ -n "$sdk" && "$sdk" != /* ]]; then sdk="$PWD/$sdk"; fi
case "${KINURIG_PORTRAIT-required}" in
    required|native) ;;
    *) echo 'KINURIG_PORTRAIT must be required or native.' >&2; exit 64 ;;
esac
cd "$(dirname "$0")/.."
for cmd in uv node npx curl; do
    if ! command -v "$cmd" >/dev/null; then echo "Missing $cmd" >&2; exit 1; fi
done
uv sync --frozen --python 3.13
export PATH="$PWD/.venv/bin:$PATH"
.venv/bin/python scripts/install_psd2live.py

# Keep fallback binaries within this installation. Never overwrite system tools.
if ! ffmpeg -hide_banner -encoders 2>/dev/null | grep -w libx264 >/dev/null; then
    uv pip install --python .venv/bin/python --target .venv/ffmpeg-tools \
        --only-binary :all: --no-deps --require-hashes -r scripts/ffmpeg-requirements.txt
    .venv/bin/python - <<'PY'
from pathlib import Path
binary, = Path(".venv/ffmpeg-tools/imageio_ffmpeg/binaries").glob("ffmpeg-*")
dest = Path(".venv/bin/ffmpeg")
if not dest.exists():
    dest.symlink_to(binary.resolve())
PY
fi
if [[ "${KINURIG_PORTRAIT-required}" == native ]]; then
    echo 'Native resolution selected. Keeping portrait textures at their original size.'
else
    cache="$HOME/.cache/kinurig"
    mkdir -p "$cache"
    if [[ -z "${KINURIG_SR_PYTHON:-}" ]]; then
        if [[ ! -f "$cache/sr-venv/pyvenv.cfg" ]]; then uv venv --python 3.13 "$cache/sr-venv"; fi
        uv pip install --python "$cache/sr-venv/bin/python" 'torch>=2.6,<3' 'numpy>=2,<3'
    fi
    file=realesr-animevideov3.pth
    weights="${KINURIG_SR_WEIGHTS:-$cache/$file}"
    if [[ -z "${KINURIG_SR_WEIGHTS:-}" && ! -f "$weights" ]]; then
        tmp=$(mktemp "$cache/weights.XXXXXX")
        trap 'rm -f "$tmp"' EXIT
        curl --disable --proto '=https' --proto-redir '=https' --fail --location --retry 2 "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/$file" -o "$tmp"
        .venv/bin/python - "$tmp" "$weights" <<'PY'
import hashlib, sys
from pathlib import Path
from kinurig.engine.artprep._sr_worker import SHA256
p = Path(sys.argv[1])
if hashlib.sha256(p.read_bytes()).hexdigest() != SHA256:
    raise SystemExit('Unexpected weights digest')
p.replace(sys.argv[2])
PY
    fi
fi
if [[ ! -x '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' ]] && ! command -v google-chrome >/dev/null; then
    .venv/bin/python -m playwright install chromium
fi

# A missing SDK should not prevent installing unrelated tools or opening Studio.
if [[ -n "$sdk" ]]; then
    if [[ ! -f "$sdk" ]]; then echo 'SDK ZIP not found. Check the supplied path.' >&2; exit 2; fi
    .venv/bin/kinurig setup --sdk-zip "$sdk"
fi
.venv/bin/python - <<'PY'
from kinurig.studio.requirements import capabilities
caps = capabilities()
missing = [key for key in caps['missing'] if key not in ('images','sdk')]
if missing: raise SystemExit('Missing local dependencies: '+', '.join(missing)+'. See README.md')
if not caps['sdk']:
    print('Local tools installed. Binding requires the official CubismSdkForWeb-5-r.4.zip.')
    print('https://www.live2d.com/en/sdk/download/web/ — save the ZIP in Downloads and rerun setup.')
    raise SystemExit(2)
print('Local tools detected. Run kinurig doctor --strict in the server environment.')
PY
