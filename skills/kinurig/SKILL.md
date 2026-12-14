---
name: kinurig
description: Install and open KinuRig Studio, set up Live2D dependencies, or turn an illustration, prompt or layer stack into an editable Live2D model. Use for Live2D 制作、自动拆图、绑定、试动、返修和版本审阅, including setup on a new machine.
---

# KinuRig · workflow 8.4

Use the user's language. For an installation request, perform the setup yourself and open Studio. Resolve `K` to the **absolute path** of [scripts/kinurig.sh](scripts/kinurig.sh) beside this file. Use `bash "$K"` for every command, even outside a checkout. No global `kinurig` command is required.

## First run and repair

1. Try `bash "$K" --version`, then `bash "$K" doctor --strict` if installed. For installation, an absent engine or missing local tools, run `bash "$K" install`. This fetches a pinned public commit into `KINURIG_HOME/tools` (default library `~/.local/share/kinurig`). Allow time for large downloads. Preserve the library and existing processes. Use default high detail unless explicitly asked for `KINURIG_PORTRAIT=native`. Keep that environment choice consistent for every command.
2. On macOS or Linux the installer needs Bash, Git, Node with npx, curl and tar. If a prerequisite is missing, use an approved package manager within the user's permissions. Bootstrap handles uv, Python, dependencies, the standalone compiler, FFmpeg, browser and portrait tools. If installation fails, inspect the first failing command and retry after fixing it. For a blocked compiler download, `KINURIG_PSD2LIVE_ARCHIVE` accepts a local official 3.9.1 DMG or tar.gz.
3. Check `bash "$K" doctor --strict` again. Exit 2 with missing capabilities is a partial install. Report only the missing items. A missing SDK can also cause `install` to exit 2 after preparing the other tools.
   - **sdk** — the owner obtains [Cubism SDK for Web](https://www.live2d.com/en/sdk/download/web/) under its terms. If the latest version differs, point to **Download Older Versions** for 5-r.4. Ask for the path to `CubismSdkForWeb-5-r.4.zip` only if needed. Rerun `install` if saved in Downloads, or `bash "$K" install "/path/to/the.zip"` elsewhere. Never accept terms for them.
   - **images** — use an inherited `GEMINI_API_KEY` from the user's secret manager. If unavailable, offer the user the exact local launch command `bash "$K" studio --ask-key --port PORT` with the real script path and a free port. Only the user types the key in their own terminal. This unlocks that Studio process only. CLI image jobs need their own inherited key. Never request, print or save credentials.
4. For setup or Studio requests, start `bash "$K" studio --port 8741` as a persistent local process. Reuse a matching running Studio or pick a free loopback port. Never stop an unrelated server. Open the local URL, verify the page and `/api` capabilities without dumping the model list. If only SDK or key is missing, Studio can still open for inspection. Recheck the **running** server after credentials change. Return the working link, readiness and a restart command. Key presence does not verify provider access.
5. For an install-only request, stop here. Do not create examples, upload art or make paid calls. For a production request continue from the current revision once the relevant capabilities and authorization are available.

## Production and review

The commands below follow `bash "$K"`. Use `bash "$K" root` to locate `docs/workflow-8.4.md` and `docs/character-spec.schema.json` in the installed engine when needed. Use absolute paths to user assets and keep them outside the managed checkout.

1. Read `list`, `history MODEL_ID` and `inspect MODEL_ID` before touching an existing project. Record project, head, base, desired framing and target. Use `doctor --strict` for complete production. For work on existing material check the capabilities relevant to that step. Report missing components without exposing secrets. Keep the default verified portrait enhancement unless the user explicitly selects KINURIG_PORTRAIT=native. In that mode preserve original textures and disclose the close-up tradeoff. Never simulate image separation, compiled geometry or native replay.
2. Use the supplied `--image`, `--layout` or `--prompt`. Select `--mode full_body` or `half_body` from the visible framing. Use `--profile dancer` for motion-aware surfaces unless asked otherwise. Check permission to send the material to the image API and incur charges. Use `--allow-images` only for authorized actions. Never put the key in a command, a prompt, a file or the chat.
3. Show the actual drawing when approval is needed. Respect approval already given for that exact drawing. For one-pass production use `build MODEL_ID --base ART_ID --expected HEAD_ID --allow-images`. To stop at separation use `cut` with the same arguments. From existing layers use `build` without the image flag.
4. Inspect the full tree and hidden paint. Check eyes, mouth interior, neck, loose hair ends, ribbon anchors, fitted panels, shoulder, elbow and wrist groups. Ask for missing underside art when registered paint is insufficient. Treat a shoulder-mounted drape as a single panel attached to the upper arm. Reserve strip segmentation for free tails. If both bindings claim a layer, replan from the continuous source. Use `packet` and `refine` for a local repair or `plan` and `prepare` for an unsplit stack. Import the result with `revise`. Preserve the original and specify author and note.
5. Verify the build ID, manifest, QA and native replay. Check both motion extremes and reversals. Report unmeasured regions, conversion losses and remaining visual concerns. Never report a neutral-pixel metric as a motion score. If a request was interrupted, check usage and the existing ledger before retrying. Avoid duplicate paid runs.
6. Keep reviewer comments scoped to the version and layer. Only record approval when the human reviewer explicitly authorizes that decision. Return the actual revision, status, delivery paths and any remaining work. Do not publish private art or upload outputs on your own.

## Inspect turns on completed builds

Use the new build's `edit-map.csv` and `edit-map.json` to link a layer to its exported ArtMesh, direct parameters, inherited deformers, physics outputs, and texture density. An unmatched layer needs inspection. Use the per-layer `edge-matte.json` record to check corrected silhouettes against dark and light backgrounds. Pixel density alone cannot establish line quality.

For long hair compare independent stops in `crown_hold.release` at 15 and 30 ticks. Check the first-frame stress input separately. Review both root travel and tip rebound against the same model before and after the change. If the sample is unavailable, report it as unmeasured. Compare recorded cursor paths and resulting head angles before attributing motion differences to a rig.

Run `bash "$K" inspect MODEL_ID --revision BUILD_ID --turn-out NEW_DIRECTORY` to measure a completed native revision without changing it. Keep the directory outside the library. Use `turn_evidence` for these fresh results and keep the stored QA separate. This works on earlier builds without a new image request.

For two builds with identical artwork and registration, use `bash "$K" compare-turn MODEL_ID NEW_DIRECTORY --previous OLD_BUILD_ID --revision BUILD_ID`. Add `--previous-project OLD_MODEL_ID` for a separate baseline project. Show the PNG with the baseline on the left. The bottom strip, when present, shows the same sampled direction change and crop. Check the background swatch and the intended hair silhouette before interpreting a gap. Use **Review → Inspect turns** for live side-by-side playback, including different drawings.

Compare the far eye with its own neutral width. Check the root and tip after a stop, the neck base, and any front-strand folds between keyed poses. Keep unavailable measurements blank. A `partial` projection cannot validate a missing nose or lip. Report what was measured and what needs human inspection. See `docs/turn-review.md` in the installed engine.

Inspect closing eyes during a gesture on every motion profile. For a short backing, compare the delivery's reversal strip with the intended spaces between locks. The solver's contact measurements describe a trial export. Use the packaged replay for the final review. If a gesture pack caused a failed hair or cloth modifier in an older build, rebuild from its reviewed layers to recompute which inputs exist when each chain is created.

From engine 0.2.2, read `temple_transitions.peak.backing` when available. For pixels inside the projected mesh inspect texture alpha, masks and opacity. For pixels outside inspect the motion range, coverage and intended openings. Show the actual frame before choosing a remedy. Missing measurements must stay unknown.
