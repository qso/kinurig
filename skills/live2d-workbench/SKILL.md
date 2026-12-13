---
name: live2d-workbench
description: Run KinuRig workflow 8.2 on an authorized drawing, prompt or registered layout. Use for editable Live2D production, layer repair, native motion review and revision handoffs.
---

# KinuRig operator

For installation or first-run setup, follow [the installation runbook](../../docs/agent-install.md). Stop after opening Studio unless production was separately requested.

Use the installed `kinurig` command or `uv run --frozen kinurig` in the checkout. Run `kinurig --version` first. Read the repository's `docs/workflow-8.2.md` for motion planning and repair commands. Keep artwork, recipes and provider credentials outside the repository. Work only on the requested model and stage.

1. Read `list`, `history MODEL_ID` and `inspect MODEL_ID` before touching an existing project. Record project, head, base, desired framing and target. Use `doctor --strict` for complete production. For work on existing material check the capabilities relevant to that step. Report missing components without exposing secrets. Keep the default verified portrait enhancement unless the user explicitly selects KINURIG_PORTRAIT=native. In that mode preserve original textures and disclose the close-up tradeoff. Never simulate image separation, compiled geometry or native replay.
2. Use the supplied `--image`, `--layout` or `--prompt`. Select `--mode full_body` or `half_body` from the visible framing. Use `--profile dancer` for motion-aware surfaces unless asked otherwise. Check permission to send the material to the image API and incur charges. Use `--allow-images` only for authorized actions. Never put the key in a command, a prompt, a file or the chat.
3. Show the actual drawing when approval is needed. Respect approval already given for that exact drawing. For one-pass production use `build MODEL_ID --base ART_ID --expected HEAD_ID --allow-images`. To stop at separation use `cut` with the same arguments. From existing layers use `build` without the image flag.
4. Inspect the full tree and hidden paint. Check eyes, mouth interior, neck, loose hair ends, ribbon anchors, fitted panels, shoulder, elbow and wrist groups. Ask for missing underside art when registered paint is insufficient. Use `packet` and `refine` for a local repair or `plan` and `prepare` for an unsplit stack. Import the result with `revise`. Preserve the original and specify author and note.
5. Verify the build ID, manifest, QA and native replay. Check both motion extremes and reversals. Report unmeasured regions, conversion losses and remaining visual concerns. Never report a neutral-pixel metric as a motion score. If a request was interrupted, check usage and the existing ledger before retrying. Avoid duplicate paid runs.
6. Keep reviewer comments scoped to the version and layer. Only record approval when the human reviewer explicitly authorizes that decision. Return the actual revision, status, delivery paths and any remaining work. Do not publish private art or upload outputs on your own.
