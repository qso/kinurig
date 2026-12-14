# Install KinuRig with a coding agent

[English](../README.md) · [简体中文](../README.zh-CN.md) · [日本語](../README.ja.md)

## Installed with the skills CLI

Run `npx skills add qso/kinurig` in the target project and choose the agent. For a non-interactive Codex install in that project, use `npx -y skills add qso/kinurig --agent codex -y`. Reload the agent if needed. For project-scoped Codex installs the launcher lives at `.agents/skills/kinurig/scripts/kinurig.sh`. For other agents, resolve it relative to the installed `SKILL.md`.

```bash
K="$PWD/.agents/skills/kinurig/scripts/kinurig.sh"
bash "$K" install
bash "$K" doctor --strict
bash "$K" studio
```

Follow [the skill](../skills/kinurig/SKILL.md) for first use and follow-up jobs. The CLI only copies the skill. Its launcher fetches a fixed engine commit into the local library on demand. It uses an existing uv or checks and installs the pinned standalone binary locally. The SDK can be supplied via `install "/absolute/path/to/archive.zip"`, `KINURIG_SDK_ZIP` or the original file in `~/Downloads`. A missing SDK leaves other tools installed and returns exit code 2. Run `doctor --strict` to check for remaining items. If only credentials are missing, the user can run `bash "$K" studio --ask-key` in their terminal. The hidden key is scoped to that server process.

Run `bash "$K" root` to locate the installed manual. Keep using this launcher for subsequent CLI jobs. Upgrading the skill may select a newer engine, leaving the model library intact. If upgrading from the early `live2d-workbench` name, use `kinurig` explicitly. Leave other skills with similar names alone.

## From a checkout or source ZIP

Use the following steps in the source root. Follow the user's language. The goal is a working local Studio with a verified environment. No paid request, example character, art upload, model build or publishing is part of setup.

## 1. Check prerequisites

- Use a trusted local macOS workstation. Check for Bash, uv, Node.js with npx, curl and tar. Bootstrap installs a local FFmpeg wheel if the libx264 encoder is absent. The installer uses Python 3.13 via uv. Linux needs compatible external tools and a browser. Native Windows has no POSIX file lock support.
- Inspect the provided checkout and use its lockfile. Use the user's package manager and trusted distribution channels for missing tools within the permission they gave. Avoid changes to global configuration. Keep dependencies, credentials and client material out of Git.
- Run `uv sync --frozen --python 3.13` and `.venv/bin/kinurig doctor`. Check the reported fields. Never dump the environment. The default profile is `required`. Only select `export KINURIG_PORTRAIT=native` if the user chooses original texture resolution. Set it before both bootstrap and Studio, including on restart.
- Bootstrap reuses an existing PSD2Live installation or downloads [PSD2Live 3.9.1](https://github.com/tsunehimatoi/psd2live/releases/tag/v3.9.1) for macOS or Linux (arm64 or x86_64, about 200 MB). It checks SHA-256 and installs the independent executable in `KINURIG_HOME/tools`. Use `KINURIG_PSD2LIVE` only for a custom executable. For a locally downloaded official DMG or tar.gz set `KINURIG_PSD2LIVE_ARCHIVE` before bootstrap. If the SDK is still pending, bootstrap will prepare other dependencies first. Keep the application outside the checkout.
- For first setup the owner must obtain the official [Cubism SDK for Web](https://www.live2d.com/en/sdk/download/web/) under its terms. Request the **path** to the unchanged `CubismSdkForWeb-5-r.4.zip`. Never accept terms on the user's behalf. Do not fetch an unofficial archive, bypass the digest or copy another project's runtime into the distribution. If the active library already has the required runtime or the archive is in Downloads, skip the path argument.
- Use the existing `KINURIG_HOME` or default library. Do not reset it. When preparing a separate library, keep it outside the repository and set its path before setup.

## 2. Install the local tools

For first setup replace the path with the supplied file. On a repeat install with a verified runtime, run the same command without the argument.

```bash
bash scripts/bootstrap.sh "/path/to/CubismSdkForWeb-5-r.4.zip"
```

The script sets up the local viewer, checks dependencies and installs Chromium if needed. The default path installs isolated PyTorch and SHA-256 checked Real-ESRGAN weights. Original resolution skips these two components. Do not switch profiles automatically after an error. If the SDK is missing, identify that dependency and its next step. Keep all other checks explicit.

## 3. Verify access and open Studio

Use a key supplied by the user's secret manager or inherited server environment. Do not ask the user to paste a key in chat. Never put secrets in command arguments, repository files or logs. If the key is missing, tell the user to use the hidden prompt in the README in their own terminal and start Studio from that same shell. The agent's shell may not inherit variables from a different terminal.

```bash
.venv/bin/kinurig doctor --strict
.venv/bin/kinurig studio --port 8741
```

Run the server as a persistent local process. If the port is busy, verify an existing KinuRig instance or choose a free loopback port. Do not terminate unrelated processes. Without a key, Studio can still open local data for inspection. Report missing capabilities and keep production marked incomplete. The preflight checks local prerequisites and key presence only. It never checks online entitlement, model availability or remaining credit.

## 4. Return a verifiable handoff

1. Confirm the root page loads. Read the local `/api` response, summarizing only workflow, version, portrait mode, readiness and missing capabilities. Do not print the model list or private paths.
2. Confirm the setup dialog lists the expected capabilities. A new library starts empty. Do not generate content to populate it.
3. Give the user the working loopback link and restart command, including any required non-secret environment settings. State which prerequisites remain, whether the reduced portrait option was selected, and that no paid API call was made.
