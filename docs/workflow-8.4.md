# Production workflow 8.4

[English](../README.md) · [简体中文](../README.zh-CN.md) · [日本語](../README.ja.md)

The commands below use `kinurig` from the active project environment. From a checkout, prefix them with `uv run --frozen`. Work outside the repository for all art and recipes. Replace identifiers with actual values from `list`, `history` and `inspect`.

Workflow 8.4 uses PSD2Live 3.9.1. You can [review turns on an existing build](turn-review.md) without rebuilding. To adopt new cuts or bindings, keep the old build and create a new revision from the appropriate layer stack.

## Changes in 8.4

- Before binding, generated artwork is checked for white spill. The reference silhouette and the cut must both show a consistent color shift toward white. The cleanup preserves alpha and skips shared files, facial paint and layers with registered joint, strip or backing receipts. Check the per-layer record in `edge-matte.json` on dark and light backgrounds. Imported layouts keep their supplied pixels.
- A missing material annotation can fall back to front-hair, rigid and ribbon tags. Explicit choices take priority. For unusually dense outlines the compiler tries a wider-spaced contour. It rejects candidates that lose previously covered ink, leave orphan vertices or remove necessary interior support.
- On a long rear group, the distance from the scalp anchor to the ends sets the common swing period. The inherited row bends are weaker and the lateral carrier uses centered turn inputs. Short hairstyles retain their existing chains. Separate head-pitch and cloth response remain available.
- The face fit measures remaining room at the outer eye across pitches, then verifies the adjusted yaw and pitch together. Review the actual exposed cheek, the eyelids and hair overlaps at intermediate angles.
- Review a quick and a slow turn before approving. The [measurement guide](turn-review.md#stops-rebounds-and-direction-changes) explains the traces and the editable layer index.

## 1. Decide what must move before cutting

Choose `half_body` for framing without legs, `full_body` for visible lower limbs. Use `--profile dancer` for motion-aware segmentation. Choose one neutral drawing with readable contours. Keep the face, neck, ears and shoulder overlaps visible where possible. Ask the artist to identify missing underside paint before binding. Keep scenery in `scene_layers/`, outside the character stack.

```bash
kinurig doctor --strict
kinurig new Portfolio --image "$HOME/art/ink.png" --mode full_body --profile dancer --spec "$HOME/art/design.json"
kinurig inspect MODEL_ID
```

`--spec` is optional. The [JSON schema](character-spec.schema.json) describes accepted fields. CLI name, framing and motion profile win. For a supplied drawing, describe the character in `identity`. Use `dynamic_elements` for moving details and `arm_gestures` for replacement poses. Prompts can also start the drawing step with `new NAME --prompt TEXT --allow-images`. Review the resulting `art` revision before spending on separation. Studio does not accept arbitrary filesystem style references.

## 2. Separate and restore surfaces

`build MODEL_ID --allow-images` from `art` runs the full chain. For an intermediate handoff use `cut MODEL_ID --allow-images`. A `live2d-part-plan` can be supplied using `--part-plan FILE` at this step. Its regions and curves belong to that drawing. The engine scales these into the coordinate system of each extraction pass. Image requests use `gemini-nano-banana-3`, Interactions revision `2026-05-20`, high thinking level and a 360-second timeout. Default art and decomposition calls use 2K, variants use 1K. Several calls may be needed for one revision.

The engine registers extraction passes, removes stray matte, separates lashes from the iris, prepares an open-mouth difference and retains dense facial plates. By default it applies the pinned portrait model to eligible plates. A sufficiently detailed original can be kept at native resolution. Missing dependencies or failed inference stop the operation. Review whether a newly exposed area belongs to hair, skin, lining or transparent space. An unobserved surface is an artistic decision. Repeating edge colour across a large missing region can create streaks.

| Element | Inspect during separation | Inspect in motion |
| --- | --- | --- |
| Back hair | Split independent tips at forks. Preserve root overlap and the plate behind the neck. | Roots follow the skull. Tips trail, reverse and settle without a vertical plateau. |
| Ribbons and skirt | Separate anchors, loose tails, folds, lining and trim. Check curved strips along their length. | Look for sliding attachments, elastic stretching and edges exposing blank paint. |
| Torso and arms | Keep fitted panels distinct from loose cloth. Check shoulder, elbow and wrist ownership and gesture variants. | Watch sleeves crossing joints, linked hands, torso seams and occlusion. |
| Face and jewelry | Preserve ear occlusion, mouth interior and independent attachments. | Check profile turns, blinks and a rigid pendant swinging about its mount. |

For explicit original resolution, set `KINURIG_PORTRAIT=native` for installation and execution. The service still performs all image passes. The source includes `portrait-detail.json` with `reason=native_requested` and unchanged RGBA plates. Resume a job with its original profile. To switch profiles start a new revision from the drawing.

## 3. Edit a layout before compiling

Use a trusted `psd2live-layout` v1 manifest named `layout_manifest.json`, its relative PNGs and its sidecar files. Copy the entire editable folder to a working directory. Do not write inside `jobs/`. Each command below needs a fresh output path.

```bash
kinurig plan layout_manifest.json motion.json
kinurig prepare layout_manifest.json motion.json prepared
kinurig revise MODEL_ID --layout prepared/layout_manifest.json --base REVISION_ID --expected HEAD_ID --author Artist
```

`plan` generates `motion-preflight` v1 for an **unsplit** layout. Review `strips`, `existing_panels`, `articulation.arms` and `review`. Keep the `input_sha256` fingerprint. A new layout needs a new plan. `prepare` applies the reviewed decisions and creates a separate layout. Preflight runs automatically on eligible dancer builds. Already segmented layouts with `motion-surfaces.json` skip repeat slicing.

An imported shoulder drape uses a `ShoulderSilk` segment in its group path and a `left` or `right` tag. The clasp belongs to the upper arm. This takes precedence over a `ribbon` tag when planning long strips. Check both shoulders with the arms raised. Keep a free hanging tail outside that group so it can receive its own sections. If an earlier plan already split the same shoulder cloth, go back to the continuous layer and regenerate the plan. Rebinding a stack of conflicting pieces cannot restore the lost overlap.

For hand-painted reconstruction use `kinurig surface layout_manifest.json registered.json assembled`. This is an advanced entry point. Supply a `surface-plan` v1 document with `manifest_sha256`, a `plates` map of local PNG `file` and `sha256` pairs, and a back-to-front `stack`. Existing layer IDs preserve their original pixels. New entries require `id`, `group`, `tags`, `material`, `label` and `plate`. For `clip` and `remove` supply arrays of polygon rings with normalized `[x,y]` pairs in the full canvas including padding. Use `backing` for registered underlying paint. The engine verifies source identity and dimensions. See [motion_stack.py](../src/kinurig/engine/artprep/motion_stack.py). A reviewed plate plan and additional paint remain artist inputs. Automatic proposals cannot reconstruct every hidden area with the same fidelity.

For one layer, export a packet, unpack it outside the library, update `fragment.json` and its PNGs in the parent layer’s native coordinates, and retain `agent_brief.json` beside the fragment. Check overlaps and group order before importing the result as a revision.

```bash
kinurig packet layout_manifest.json task.zip --layer LAYER_ID
kinurig refine layout_manifest.json work/fragment.json refined --layer LAYER_ID
kinurig revise MODEL_ID --layout refined/layout_manifest.json --author Artist
```

## 4. Bind, replay and review

```bash
kinurig build MODEL_ID --base REVISION_ID --expected HEAD_ID --author Rigger
kinurig inspect MODEL_ID
kinurig history MODEL_ID
kinurig review MODEL_ID comment --revision BUILD_ID --layer LAYER_ID --body 'Check the inner seam on the left turn' --author Reviewer
kinurig review MODEL_ID resolve --revision BUILD_ID --thread THREAD_ID --author Artist
kinurig review MODEL_ID approve --revision BUILD_ID --author Reviewer
```

Binding from a prepared stack runs locally with the external compiler, SDK, Node and browser. Inspect material assignments, boundary spacing, interior flow and triangles before approval. The neutral comparison slider compares source pixels. Inspect actual deformation in the native viewer. Replay slow circles, rapid reversals, blinks, diagonal looks and arm gestures. Compare the **same revision** across targets. The compiler's conversion report records approximated and dropped features. A high neutral restack score alone says little about motion.

Use **Review → Inspect turns** for the delivered native rig. Start by holding the head still after a turn. Reverse quickly at different pitches, compare the temple, and replay a shared gesture to check the shoulder. See [measuring turns](turn-review.md) for the CLI commands, limitations and how to choose between a paint repair, a rig change and a new cut.

**Rebuilding older revisions with 0.2.1.** All three profiles now check the eyelid mesh against the rig's actual gaze, smile and opening axes. The check preserves the open drawing and rehearses changes in a temporary native export. A missing axis or incompatible grid prevents the correction. Inspect the closing arc during a gesture even when the neutral frame looks clean.

For short hair and braids, keep the central backing separate from moving side locks. If the backing is continuous, KinuRig can check [its travel against the visible silhouette](turn-review.md#a-short-backing-behind-moving-side-locks). Inspect the delivered turn strip and the shape of deliberate openings between strands. No extra image generation is involved.

**Pose packs and motion.** The final physics inspector may show an expression or pose input that only becomes available later in the modifier stack. When writing a hair or cloth chain back to its original position, KinuRig checks which modifier first creates each input. An earlier chain cannot depend on a later provider. The later provider and its controls remain in the project. The rig checks that each edited chain still exists and is active before skinning. For an older build with a failed physics modifier, start a new build from the reviewed layers. Resuming after the rig stage would reuse the faulty modifier.

Comments belong to one revision. `pass` records a completed review item. `reopen` reopens a thread and clears that revision’s approval. `approve` is a named human decision and preserves every machine warning. `revise MODEL_ID --base OLD_ID --restore` creates a fresh head from earlier sources. `--expected HEAD_ID` prevents a stale edit from displacing a newer head.

## 5. Recover without losing work

Inspect the head and check whether another worker is running. For an interrupted or failed build or cut, `kinurig resume MODEL_ID` uses durable stage output. Add `--allow-images` only after checking pending requests and cost. If input pixels or design intent changed, start a new revision. Keep the library backed up and restrict access to recipients with artwork rights. Machine status, human sign-off and the target application's visual result are separate evidence.
