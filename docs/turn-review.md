# Reviewing a head turn

Open **Review → Inspect turns** on a completed native build. Start with one model, then select an older version on the left. The current build stays on the right.

1. Look diagonally down, then up. Check the far eyelid against the bangs, the chin against the collar and the ear behind the cheek. The pose buttons use the shared angle range.
2. Sweep side to side, then stop. The top of long hair should stay attached while the ends continue. Watch which part of the hair moves first when the direction changes.
3. Circle the cursor. Pause at the side where a seam appears. Compare that area with the isolated backing on the turn sheet. Check whether the opening is part of the intended silhouette.
4. Switch to the full figure. Raise an arm with a shared clip. Check the clasp, the path of the hanging fabric and the elbow separately.

Live comparison sends both players the same pointer input. Each rig runs its own physics. Clips are paired only when name and duration match uniquely. Use the fixed-camera export when exact pose registration matters.

## Save evidence outside the library

From a checkout use `uv run --frozen kinurig`. Replace upper-case identifiers with values from `kinurig list` and `kinurig history MODEL_ID`. Each output directory must be new and outside `KINURIG_HOME`. These operations use the local native preview, exported files, SDK and browser. They require no image service and leave the two revisions unchanged.

```bash
kinurig inspect MODEL_ID --revision BUILD_ID --turn-out ./turn-current
kinurig compare-turn MODEL_ID ./turn-pair --previous OLD_BUILD_ID --revision BUILD_ID
```

For a baseline in a separate project add `--previous-project OLD_MODEL_ID` to the second command. The two builds must have the same canvas, reference position and decoded source pixels. Keep the original reference files with each layout. The comparison checks that each preview matches its own exported MOC and physics, and that actual angles match the common target. Both inputs must be completed builds with a native player.

- `inspect` returns stored QA. With `--turn-out`, read the additional `turn_evidence` for fresh measurements, including on earlier builds. It writes `native-turn-review.json` and a PNG when photographs are available.
- `compare-turn` writes `turn-comparison.png` with the earlier build on the left and the current one on the right. Both use the same crop. The JSON includes input digests, actual angles, facial measurements, hair motion and direction changes.
- Builds with a corrected front strand also expose `qa/strand-projection.json`. A new inspection of an old rig cannot reconstruct an absent calibration history.

If the inspector finds a gap during a direction change, the bottom strip shows the actual sampled frames. In a single-build report it follows three nearby times within that turn. In a paired report it picks the largest detected gap across **both** builds, then uses the same sample time, crop and background for each. The swatch identifies the background color, chosen to contrast with the paint. The JSON stores the zero-based sample indices, crop coordinates and background RGB in `temple_transitions.sheet`. The crop shows where to look. The number below it measures the largest connected gap along the sampled cheek for that entire frame.

## What the measurements mean

| Signal | Method | What to check |
| --- | --- | --- |
| Face projection | A second native instance measures each eye mesh against its own neutral width. Eye spacing, travel and nose and lip offsets use neutral eye spacing. Angles combine both turn directions with up, level and down. | Check visible lids, lashes, pupils and expression masks separately. Width measures a projected mesh. |
| Crown and tips | For each side, hold up to 30° yaw for 75 frames at 60 Hz. Report peak additional horizontal travel of the upper and lower vertex groups from the first held frame, divided by neutral face width. | A small root value is useful only if the tips still move and the silhouette holds. |
| Temple coverage | Compare the cheek edge with the neutral silhouette. Look for connected areas of newly transparent pixels between cheek and hair. Six changes of direction use 13 sample times each at 60 Hz in a 768 × 660 view. | The result counts affected samples out of 78. One gap can persist across several samples. Shorter events can fall between samples. |
| Neck base | Sweep 37 yaw positions with the remaining axes at rest. Measure the spread of vertical displacement near the base in model pixels. | Check the collar stays with the torso and the upper edge follows the jaw. |
| Strand geometry | Inspect triangle orientation on the native mesh at keys and between keys. Repeat the verification sweep on the final exported meshes after grouping. | Counts include one observation per strand and sampled pose. A mesh can remain upright and still intersect its neighbour. |

`partial` preserves available eye measurements when a generated rig lacks a separate nose or closed lip. Missing fields stay absent. `not_measured` indicates missing evidence. `not_applicable` covers unsupported arrangements such as a missing independent face surface. `review` means the report contains findings to inspect. A successful measurement does not grant human approval.

## Where to make a correction

- **The gap is already in the layer stack.** Inspect which paint is underneath before the moving part is added. Supply registered backing with `surface` or repair the layer with `packet` and `refine`. Contact treatment uses available paint. Missing artwork may still need an artist.
- **The gap appears only on reversal.** Check the underlying hair before increasing damping. Automatic temple correction requires a single unambiguous central backing behind the face covering at least 95% of its inset core. A parted style can keep deliberate gaps. Without a verified plate the reversal count is advisory.
- **A lock folds in a diagonal pose.** The `dancer` solver considers independently keyed front strands. It probes the existing deformation and checks candidate keyforms in disposable projects. Unresolved folds remain review findings. If the two tips turn independently, separate them in the source and preserve root overlap.
- **The face stays flat.** With the `dancer` or `lively` profile, the engine can correct residual yaw and its interaction with pitch after the first head fit. It requires independent facial surfaces and checks edits in both native Cubism and the Web runtime. Existing strong perspective, missing landmarks or a failed candidate leave the original projection in place. The limits are artistic defaults, not a universal face shape.
- **A sleeve competes with a ribbon.** Decide which body part owns the attachment before cutting. See the [layer planning steps](workflow-8.3.1.md#3-edit-a-layout-before-compiling).

Keep the original build, inspect the native revision in motion and check your target application before delivery. Neither neutral pixel agreement nor a count of sampled defects is a commercial quality score.

## A short backing behind moving side locks

Starting with KinuRig 0.2.1, all motion profiles can use a short backing even when there are no independent long hair controls. This pass requires one visible face, one continuous central rear layer covering at least 95% of the inset face, and a rear mesh keyed only on symmetric yaw and pitch axes within the replay range. The backing must be shorter than 1.2 face heights. A parted pair, an ambiguous stack or insufficient coverage leaves the rig untouched.

The fitter renders the original rig in a disposable project. At each pitch it measures how far each vertex can move before crossing the narrowest visible outline during a turn. It limits stretch between nearby vertices and protects triangle area. Only existing keys on the hidden layer can change. A second native export checks the result on the keys and between them.

The fitter replays the same 78 samples on both exports. It requires a smaller peak, at least a 50% reduction in the sum of the largest connected gap per sample, no newly affected samples, and at most two pixels of outward movement on any measured row. If only the outline fails, the fitter can retry once from the untouched source with less room. Failed candidates are discarded.

Inspect `rig_features.material_motion.follow_through.temples` for the decision, including `verification` and `contact` when measured. These numbers describe the fitting trial. **Use the final packaged replay to judge the delivery.** Later changes to head movement and physics can expose different pixels. A successful change can still leave a visible gap and trigger review. A short backing does not provide evidence about the motion of long hair.

## Where the background shows through

From engine 0.2.2, look for `temple_transitions.peak.backing` in a fresh inspection or in each model of a paired report. The inspector projects the registered rear mesh at the worst recorded turn and checks the centre of every pixel of the largest connected gap against the actual triangles. The two counts add up to that sample's gap area.

- **`inside_mesh_px`** means a triangle reaches that position but the rendered portrait is transparent. Inspect the backing texture, alpha, masks and opacity at this pose. A larger mesh alone may still carry transparent pixels.
- **`outside_mesh_px`** means the registered plate cannot support that pixel at this instant. Check the range of the moving foreground, the backing edge and whether this opening is intentional before changing the cut.

A missing peak or an unidentified plate leaves the diagnosis absent. Both types of gap can coexist. The counts locate a symptom and do not establish a unique cause. This inspection does not change the rig or any approval threshold.
