# KinuRig

**Turn an illustration into an editable Live2D rig, with a reviewable history of every pass.**

English · [简体中文](README.zh-CN.md) · [日本語](README.ja.md)

[![Layer separation and cursor tracking in KinuRig. Click to play the full demo.](docs/workflow-preview.gif)](https://d1.music.126.net/dmusic/kinurig/kinurig-v8-halo-3842c26c3913.mp4)

**[▶ Watch the full demo · 33 seconds](https://d1.music.126.net/dmusic/kinurig/kinurig-v8-halo-3842c26c3913.mp4)** · 1080p60 · Halo

Recorded on V8 with some steps edited and sped up. Studio now runs workflow 8.4. The source distribution excludes the character model files and soundtrack.

KinuRig brings workflow **8.4** to a local web studio, a JSON CLI and an [agent skill](skills/kinurig/SKILL.md). Start with artwork you can use, a prompt, or a registered layer stack. Run the whole build after approving the drawing, or pause at the layer sheet to correct occlusion, materials and outlines. The same engine handles both paths.

[New in 8.4](docs/workflow-8.4.md#changes-in-84) · Compare quick and slow turns, inspect edge cleanup and find each drawing’s rig controls in the exported CSV.

```text
Drawing → separation & inpainting → motion surfaces → mesh & binding → native replay
             ↓                           ↓                  ↓               ↓
         editable PSD             registered PNGs     Cubism project   VTube / Web
```

**Watch a turn before you approve a build.** Open **Review → Inspect turns**. Place an earlier revision on the left and drive both heads with the same cursor. Watch the far eye, the gap behind the temple and how the hair settles after a stop. [Export a fixed-camera comparison](docs/turn-review.md) to see which differences survive compilation.

## Start with an agent

Paste this into a coding agent with terminal access.

> Run `npx skills add qso/kinurig` and use the kinurig skill to install and open KinuRig Studio. Keep the default quality, verify dependencies and give me the local URL. Do not create a character or call paid APIs during setup.

Or run this in your project, select your agent, then ask it to **use kinurig to install and open Studio**.

```bash
npx skills add qso/kinurig
```

The command installs the skill. First use sets up the production tools. Restart the agent if it cannot see the skill yet. Have Node.js with npx, Git, Bash, curl and tar available. The skill handles the pinned engine, uv, Python, PSD2Live, FFmpeg, browser and default portrait enhancement in user-owned directories. No manual clone is needed.

Two things require your input for full production.

1. Obtain `CubismSdkForWeb-5-r.4.zip` from [Live2D](https://www.live2d.com/en/sdk/download/web/). If the current version differs, check **Download Older Versions** for 5-r.4. Leave it intact in Downloads and ask the agent to resume. A working runtime is reused.
2. Supply `GEMINI_API_KEY` through the local environment, or ask the agent for the `studio --ask-key` command. Enter the key privately in your terminal for that Studio session only. Keep keys out of chat.

**Next**, try “Use kinurig to separate this full-body drawing and pause for a hair and clothing review” or “Compare the last two revisions of my model”. See [setup and troubleshooting](docs/agent-install.md).

**Optional original resolution.** The default uses Real-ESRGAN for small facial and front hair textures. To omit those weights and PyTorch, set `export KINURIG_PORTRAIT=native` before installation and again in each new Studio or CLI shell. You can request that mode in the agent prompt. Original pixels are preserved and close-ups can be softer. Image access, mattes, separation, expressions, rigging and QA remain unchanged. To restore the default use `unset KINURIG_PORTRAIT`, rerun bootstrap and restart Studio. Existing revisions are preserved.

## Manual setup and requirements

Verified on Apple Silicon macOS. For manual setup, install Bash, [uv](https://docs.astral.sh/uv/), Node.js with `npx` and `curl`. Bootstrap adds FFmpeg to the local environment if a libx264 encoder is missing. Linux has not been verified end to end. Store models, SDKs and art outside the checkout.

| Required capability | How to supply it |
| --- | --- |
| Drawing and separation | Export `GEMINI_API_KEY` with access to `gemini-nano-banana-3` and the Interactions API including `layer_decomposition`. A key alone cannot prove access or quota. |
| Portrait detail (default) | Bootstrap installs PyTorch in an isolated environment and verifies [Real-ESRGAN animevideov3](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0) weights by SHA-256. |
| Binding and export | Bootstrap reuses an existing PSD2Live executable or downloads the official [PSD2Live 3.9.1](https://github.com/tsunehimatoi/psd2live/releases/tag/v3.9.1) (~200 MB), verifies SHA-256 and installs it under `KINURIG_HOME/tools`. Supports macOS and Linux on arm64 and x86_64. |
| Playback and QA | Obtain `CubismSdkForWeb-5-r.4.zip` from [Live2D](https://www.live2d.com/en/sdk/download/web/). Keep the original ZIP. Bootstrap verifies it and builds the viewer locally. Use Chrome or the Playwright Chromium installation. |

In this directory, replace the SDK path and enter the key at the hidden prompt. Set the key in each new terminal or inject it with your secret manager. `.env.example` documents names only.

```bash
bash scripts/bootstrap.sh "/absolute/path/to/CubismSdkForWeb-5-r.4.zip"
export GEMINI_API_KEY="$(.venv/bin/python -c 'import getpass; print(getpass.getpass("Gemini API key: "))')"
uv run --frozen kinurig doctor --strict
uv run --frozen kinurig studio
```

Open **http://127.0.0.1:8741**. Select English, 简体中文 or 日本語, create a model, choose half or full body and pick a motion profile. `dancer` enables the motion-aware build path. `lively` and `calm` select different movement profiles. The drawing should have a clear silhouette, distinct fingers, separated hair tips and a readable waist. Keep scenery separate.

`doctor --strict` exits with **2** for missing requirements. It checks local tools and credential presence without calling the image service. Generation stops if required capabilities are unavailable. Supplying finished layers starts at binding. It never invokes a substitute image model. Each paid operation requires explicit permission. Drawings, crops and prompts can leave your machine for those operations. Read [security and costs](SECURITY.md) before using client artwork.

## First build

1. Inspect the drawing. Run the complete build, or choose separation first and review each layer before binding. Prompt input adds a paid drawing step and stops for artwork approval.
2. In the layer tree, search, isolate and hide parts. Inspect fill under moving edges. Replace a layer with an aligned, same-size PNG or change its material to create a new revision. Bind the selected source revision.
3. Check actual compiled vertices and faces in Mesh. In Motion, move the pointer in slow circles and reverse at the extremes. Review hair roots, garment overlaps, elbows and eye closure. Inspect QA and conversion reports before authorizing delivery. Search by layer name or parameter ID. Part sliders only affect the preview. Expand **Layer and parameter IDs** to see the original identifiers.
4. Compare revisions with the wipe control. Leave named comments on individual parts. Resolve open threads before approval. Restoring a previous revision creates a new head and preserves the prior result. Rebuild after source edits.

### CLI and agents

Run these from the checkout. Replace `MODEL_ID`, `REVISION_ID` and `LAYER_ID` with values from the JSON output. Use **one** of the two build paths per source.

```bash
uv run --frozen kinurig new Portfolio --image "$HOME/art/portrait.png" --mode full_body --profile dancer
uv run --frozen kinurig list
uv run --frozen kinurig build MODEL_ID --allow-images
uv run --frozen kinurig inspect MODEL_ID
```

For a staged review, start from the artwork revision instead.

```bash
uv run --frozen kinurig cut MODEL_ID --base REVISION_ID --allow-images
uv run --frozen kinurig inspect MODEL_ID
uv run --frozen kinurig revise MODEL_ID --layer LAYER_ID --replace "$HOME/art/fix.png" --author Artist
uv run --frozen kinurig build MODEL_ID
uv run --frozen kinurig history MODEL_ID
```

Use `new NAME --prompt "…" --allow-images` for a drawing or `new NAME --layout /path/to/layout_manifest.json` for an existing stack. For a full-body layout pass `--mode full_body`. Use `--spec` with a prompt or drawing for [structured art direction](docs/character-spec.schema.json). See [workflow 8.4](docs/workflow-8.4.md) for advanced cuts and recovery.

## Files and troubleshooting

`KINURIG_HOME` defaults to `~/.local/share/kinurig`. Set it **before** setup to relocate the library. Back up the entire library with Studio stopped. Each `jobs/<revision-id>/` holds its sources and evidence. Use `layers.zip` after cutting, `sources.zip` for PSD / layout / PNG / `.psd2live`, `cubism.zip` for `.cmo3` and `.can3`, `vtube.zip` for tracking, and `web.zip` for web playback. Check `manifest.json` and `qa/acting-review.json` for conversion limitations and replay results.

| Symptom | Action |
| --- | --- |
| Missing `images` or a service rejection | Export the key in the server shell, restart Studio and verify model entitlement and quota with your provider. |
| Missing `weights` or `torch` | Rerun bootstrap. For managed installations set `KINURIG_SR_WEIGHTS` and `KINURIG_SR_PYTHON` to the verified weights and the isolated interpreter. |
| Custom or offline PSD2Live | Set `KINURIG_PSD2LIVE` to an existing executable or set `KINURIG_PSD2LIVE_ARCHIVE` to the original [3.9.1 release](https://github.com/tsunehimatoi/psd2live/releases/tag/v3.9.1) DMG or tar.gz for your platform before bootstrap. The compiler runs as a separate process. |
| Missing `sdk`, `compiler` or `browser` | Check the exact SDK archive, executable permissions and browser installation. Run `uv run --frozen playwright install chromium` if needed. |
| Interrupted job | Check history and provider usage before `resume MODEL_ID`. Paid work requires renewed consent. |
| `needs_review` | Inspect flagged motion and exports. Prepare a corrected revision and rebuild. Automatic checks cannot certify artistic quality. |

## Acknowledgments

Special thanks to [PSD2Live](https://github.com/tsunehimatoi/psd2live) for rigging, export and web playback. [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) and [PyTorch](https://pytorch.org/) power local detail enhancement.

We also thank [Al2d](https://github.com/handsomepwy/Al2d), [Mesh Avatar Studio](https://github.com/shinshin86/mesh-avatar-studio) and [See-through](https://github.com/shitagaki-lab/see-through) for sharing their work on edge cleanup, image alignment and layer separation. See [third-party notes](THIRD_PARTY.md).

[Architecture](docs/architecture.md) · [Contributing](CONTRIBUTING.md) · [Third-party licenses](THIRD_PARTY.md) · [MIT](LICENSE)
