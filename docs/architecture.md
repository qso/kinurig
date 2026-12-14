# Architecture

KinuRig has one production path. The web interface and agent use the same revision operations as the CLI. Package versions track application changes. Workflow **8.3.1** identifies the production recipes and quality requirements.

```text
      web/ → studio/server.py       CLI / agent → cli.py
                    ↘                  ↙
                 studio/production.py ↔ studio/store.py
                           ↓
       engine/generation.py → engine/pipeline.py → studio/inspection.py
          ↓             ↓             ↓             ↓
       provider      artprep       rigging       native QA
          ↓             ↓             ↓             ↓
     image service   SR worker    PSD2Live     SDK + browser
```

| Boundary | Responsibility |
| --- | --- |
| `studio/requirements.py` | Check stage requirements before work. `draw` needs image access. `cut` also needs portrait inference in the default profile. The explicit native profile preserves the original textures. `build` on layers needs the compiler, Node, SDK, browser and FFmpeg with libx264. The complete build requires all of them. |
| `studio/store.py` | Local model index, immutable completed snapshots, locking, expected-head checks, history and review threads. A failed job remains visible. |
| `engine/providers/` | The image protocol, pending requests and usage. Credentials stay in the server process and the authorized image worker. |
| `engine/artprep/` and `engine/packaging/` | Register painted layers, prepare expressions, plan independent motion surfaces, produce editable PSD and density-preserving layout files. |
| `engine/rigging/` | Infer material and attachment behavior, fit contour and interior meshes and call PSD2Live as a separate executable. |
| `engine/qa/` and `engine/cubism_view/` | Inspect neutral restacks, exported assets, real renderer samples and replay. Renderer libraries are supplied separately. |
| `studio/inspection.py` | Match layer and compiled drawable identities, compute revision differences and expose only selected artifacts. |
| `web/` | Local HTML, CSS and ES modules. Three interface locales. Source layer names and low-level engine diagnostics can retain their original language. |

## State and data

`art` is a drawing. `source` contains editable layers. `working` reserves the current head for the worker. `ready` and `needs_review` are completed machine results. A failure creates a `failed` record. A human approval is a separate pointer. Editing source creates a child revision and requires a fresh bind for geometry and playback. Discarding a browser tab does not erase a completed revision.

Use `KINURIG_HOME` for the private library. Each revision has its own `jobs/<id>` directory. Input hashes and recipe hashes protect artwork identity. Bundle outputs and `manifest.json` belong to that revision. The runtime cache is keyed by the SDK digest, bridge source and compiler version. Shared weights live in `~/.cache/kinurig`. Keep the library on local storage supporting POSIX locks. Coordination assumes a trusted workstation and named reviewers. No remote accounts, access control or multi-host synchronization are provided.

## Measuring a turn

The source planner resolves shoulder attachment before proposing free strips. The rigging pass measures the existing keyforms in the exported model. It evaluates candidate edits on copies, then validates the accepted projection on the final export. The Web runtime and native Cubism preview remain separate targets. The QA pass records measurements against the native files, including the physics digest, and exposes the [turn review](turn-review.md) in Studio and the CLI. Re-inspecting an older build writes to a fresh directory outside the library.

## Extension rules

Keep character-specific paint, model IDs and geometry in input data. A new material should declare its attachment and deformation rules and expose QA evidence. A provider change needs actual transparent art, ordered layers, approved-ink registration, open-mouth variants and recoverable billing behavior. Never silently swap an unavailable dependency for a weaker path. Compare identical inputs and pointer trajectories in the native viewer before changing the production defaults.
