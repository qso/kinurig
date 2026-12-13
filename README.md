# KinuRig

**Turn an illustration into an editable Live2D rig, with a reviewable history of every pass.**

English · [简体中文](README.zh-CN.md) · [日本語](README.ja.md)

KinuRig brings workflow **8.2** to a local web studio, a JSON CLI and an [agent skill](skills/live2d-workbench/SKILL.md). Start with artwork you can use, a prompt, or a registered layer stack. Run the whole build after approving the drawing, or pause at the layer sheet to correct occlusion, materials and outlines. The same engine handles both paths.

```text
Drawing → separation & inpainting → motion surfaces → mesh & binding → native replay
             ↓                           ↓                  ↓               ↓
         editable PSD             registered PNGs     Cubism project   VTube / Web
```

## [Install with a coding agent](docs/agent-install.md)

Give a terminal-capable agent the source folder and paste this prompt. You supply the official SDK and configure your own credentials locally.

```text
Follow docs/agent-install.md to install KinuRig workflow 8.2 here with the default high-detail profile. Check dependencies, install local tools, run doctor --strict, start and open Studio, and return the local URL and any missing requirements. Tell me how to obtain the SDK or configure credentials locally if necessary. Never request keys in chat, upload art, create a model or call paid APIs.
```

**Optional original resolution.** The default uses Real-ESRGAN for small facial and front hair textures. To omit those weights and PyTorch, set `export KINURIG_PORTRAIT=native` before installation and again in each new Studio or CLI shell. You can request that mode in the agent prompt. Original pixels are preserved and close-ups can be softer. Image access, mattes, separation, expressions, rigging and QA remain unchanged. To restore the default use `unset KINURIG_PORTRAIT`, rerun bootstrap and restart Studio. Existing revisions are preserved.

## Set up a production workstation

Use macOS with Bash, [uv](https://docs.astral.sh/uv/), Node.js with `npx`, `curl`, and FFmpeg with the `libx264` encoder for action previews. The source uses POSIX file locks. Linux requires a compatible compiler and browser and has not been verified here. Use a trusted local account. Put models, SDKs and art **outside** your checkout.

| Required capability | How to supply it |
| --- | --- |
| Drawing and separation | Export `GEMINI_API_KEY` with access to `gemini-nano-banana-3` and the Interactions API including `layer_decomposition`. A key alone cannot prove access or quota. |
| Portrait detail (default) | Bootstrap installs PyTorch in an isolated environment and verifies [Real-ESRGAN animevideov3](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0) weights by SHA-256. |
| Binding and export | Install [PSD2Live 3.9.1](https://github.com/tsunehimatoi/psd2live/releases/tag/v3.9.1) separately. Set `KINURIG_PSD2LIVE` to its executable if it is outside `PATH` or `/Applications`. |
| Playback and QA | Obtain `CubismSdkForWeb-5-r.4.zip` from [Live2D](https://www.live2d.com/en/sdk/download/web/). Keep the original ZIP. Bootstrap verifies it and builds the viewer locally. Use Chrome or the Playwright Chromium installation. |

In this directory, replace the two paths and enter the key at the hidden prompt. Run the export commands in each new terminal, or inject the variables with your secret manager. `.env.example` documents names only.

```bash
export KINURIG_PSD2LIVE="/absolute/path/to/psd2live"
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
3. Check actual compiled vertices and faces in Mesh. In Motion, move the pointer in slow circles and reverse at the extremes. Review hair roots, garment overlaps, elbows and eye closure. Inspect QA and conversion reports before authorizing delivery.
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

Use `new NAME --prompt "…" --allow-images` for a drawing or `new NAME --layout /path/to/layout_manifest.json` for an existing stack. For a full-body layout pass `--mode full_body`. Use `--spec` with a prompt or drawing for [structured art direction](docs/character-spec.schema.json). See [workflow 8.2](docs/workflow-8.2.md) for advanced cuts and recovery.

## Files and troubleshooting

`KINURIG_HOME` defaults to `~/.local/share/kinurig`. Set it **before** setup to relocate the library. Back up the entire library with Studio stopped. Each `jobs/<revision-id>/` holds its sources and evidence. Use `layers.zip` after cutting, `sources.zip` for PSD / layout / PNG / `.psd2live`, `cubism.zip` for `.cmo3` and `.can3`, `vtube.zip` for tracking, and `web.zip` for web playback. Check `manifest.json` and `qa/acting-review.json` for conversion limitations and replay results.

| Symptom | Action |
| --- | --- |
| Missing `images` or a service rejection | Export the key in the server shell, restart Studio and verify model entitlement and quota with your provider. |
| Missing `weights` or `torch` | Rerun bootstrap. For managed installations set `KINURIG_SR_WEIGHTS` and `KINURIG_SR_PYTHON` to the verified weights and the isolated interpreter. |
| Missing `sdk`, `compiler` or `browser` | Check the exact SDK archive, executable permissions and browser installation. Run `uv run --frozen playwright install chromium` if needed. |
| Interrupted job | Check history and provider usage before `resume MODEL_ID`. Paid work requires renewed consent. |
| `needs_review` | Inspect flagged motion and exports. Prepare a corrected revision and rebuild. Automatic checks cannot certify artistic quality. |

[Architecture](docs/architecture.md) · [Contributing](CONTRIBUTING.md) · [Third-party licenses](THIRD_PARTY.md) · [MIT](LICENSE)
