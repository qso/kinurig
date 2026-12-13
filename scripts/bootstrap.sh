#!/usr/bin/env bash
# Install public dependencies and validate the user's official SDK on macOS/Linux.
set -euo pipefail
umask 077
unset GEMINI_API_KEY
if [[ $# -gt 1 || ( $# -eq 1 && ! -f "$1" ) ]]; then
    echo 'Usage: bash scripts/bootstrap.sh [/path/to/CubismSdkForWeb-5-r.4.zip]' >&2
    exit 64
fi
sdk=""
if [[ $# -eq 1 ]]; then sdk="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; fi
case "${KINURIG_PORTRAIT-required}" in
    required|native) ;;
    *) echo 'KINURIG_PORTRAIT must be required or native.' >&2; exit 64 ;;
esac
cd "$(dirname "$0")/.."
for cmd in uv node curl ffmpeg; do
    if ! command -v "$cmd" >/dev/null; then echo "Missing $cmd" >&2; exit 1; fi
done
uv sync --frozen --python 3.13
.venv/bin/python scripts/install_psd2live.py
if [[ -n "$sdk" ]]; then
    uv run --frozen kinurig setup --sdk-zip "$sdk"
else
    .venv/bin/python - <<'PYTHON'
from kinurig.engine.cubism_view.runtime import runtime_cache, SDK
if not all((runtime_cache() / f).is_file() for f in ("core.js","framework.js")):
    raise SystemExit(f"First installation requires the official {SDK}.zip. Pass the ZIP path to bootstrap.sh.")
PYTHON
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
    curl --proto '=https' --proto-redir '=https' --fail --location --retry 2 "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/$file" -o "$tmp"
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
    uv run --frozen playwright install chromium
fi
.venv/bin/python - <<'PY'
from kinurig.studio.requirements import capabilities
missing = [key for key in capabilities()['missing'] if key!='images']
if missing: raise SystemExit('Missing local dependencies: '+', '.join(missing)+'. See README.md')
print('Local tools detected. Provide GEMINI_API_KEY in your shell, then run uv run --frozen kinurig doctor --strict.')
PY
