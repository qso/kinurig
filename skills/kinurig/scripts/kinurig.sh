#!/usr/bin/env bash
# The skills CLI copies this directory alone. Keep the engine outside agent projects.
set -euo pipefail
umask 077
revision=48fbd0de490f15d855bc99f95ad9231cc795fa16
upstream=https://github.com/qso/kinurig.git
export KINURIG_HOME="${KINURIG_HOME:-$HOME/.local/share/kinurig}"
if [[ "$KINURIG_HOME" != /* ]]; then
    echo "Set KINURIG_HOME to an absolute path." >&2
    exit 64
fi
tools="$KINURIG_HOME/tools"
engine="$tools/kinurig/$revision"
cli="$engine/.venv/bin/kinurig"
unset VIRTUAL_ENV PYTHONPATH PYTHONHOME UV_PROJECT_ENVIRONMENT

ensure_uv() {
    if command -v uv >/dev/null; then return; fi
    local target digest archive base
    case "$(uname -s)-$(uname -m)" in
        Darwin-arm64) target=aarch64-apple-darwin; digest=301f72afaf54060f92da7016cb0115bd077f43a9c8e39c1d8170a0bac80fd398 ;;
        Darwin-x86_64) target=x86_64-apple-darwin; digest=e1ca175824f1056589ce9908f7631879ebc3c36535b5e63dc06510beb370b4c1 ;;
        Linux-aarch64|Linux-arm64) target=aarch64-unknown-linux-gnu; digest=c36fe17937ff6bd16dc42fc13854b5465999fcab2efe0af559381e945e3c6001 ;;
        Linux-x86_64) target=x86_64-unknown-linux-gnu; digest=ec7a99cd05e0cd7f80243f135ce1361c76835cb0ee60055d14d20eba8eba1460 ;;
        *) echo 'Install uv from https://docs.astral.sh/uv/ and retry.' >&2; exit 1 ;;
    esac
    base="$tools/uv/0.12.9/$target"
    if [[ ! -x "$base/uv" ]]; then
        archive="$scratch/uv.tar.gz"
        curl --disable --fail --silent --show-error --location --retry 2 --connect-timeout 20 \
            --proto '=https' --proto-redir '=https' --max-time 600 \
            "https://github.com/astral-sh/uv/releases/download/0.12.9/uv-$target.tar.gz" -o "$archive"
        node -e 'const fs=require("node:fs"), crypto=require("node:crypto");
            if (crypto.createHash("sha256").update(fs.readFileSync(process.argv[1])).digest("hex") !== process.argv[2])
                throw Error("Unexpected uv checksum")' "$archive" "$digest"
        mkdir -p "$base"
        tar -xzf "$archive" -C "$scratch" "uv-$target/uv"
        mv "$scratch/uv-$target/uv" "$base/uv"
    fi
    export PATH="$base:$PATH"
}

case "${1:-}" in
    install)
        shift
        unset GEMINI_API_KEY GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE
        if [[ $# -gt 1 ]]; then echo 'Usage: kinurig.sh install [SDK.zip]' >&2; exit 64; fi
        for cmd in git node npx curl tar; do
            if ! command -v "$cmd" >/dev/null; then echo "Missing $cmd" >&2; exit 1; fi
        done
        mkdir -p "$tools/kinurig"
        scratch=$(mktemp -d "$tools/kinurig/install.XXXXXXXX")
        cleanup() {
            node -e 'require("node:fs").rmSync(process.argv[1],{recursive:true,force:true})' "$scratch"
        }
        trap cleanup EXIT
        if [[ ! -e "$engine" ]]; then
            git init -q "$scratch/source"
            GIT_TERMINAL_PROMPT=0 git -C "$scratch/source" fetch --quiet --no-tags --depth=1 "$upstream" "$revision"
            git -C "$scratch/source" checkout --quiet --detach "$revision"
            mv "$scratch/source" "$engine"
        fi
        if [[ "$(git -C "$engine" rev-parse HEAD)" != "$revision" ]] ||
           ! git -C "$engine" diff --quiet HEAD --; then
            echo 'Managed source was modified. Preserve any edits and move it aside before retrying.' >&2
            exit 1
        fi
        ensure_uv
        bash "$engine/scripts/bootstrap.sh" "$@"
        ;;
    root) printf '%s\n' "$engine" ;;
    *)
        if [[ ! -x "$cli" ]]; then
            echo 'Run this skill with install first.' >&2
            exit 2
        fi
        export PATH="$engine/.venv/bin:$PATH"
        exec "$cli" "$@"
        ;;
esac
