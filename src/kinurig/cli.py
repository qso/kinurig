"""Stable local commands. Every command except the Studio server returns JSON."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from . import WORKFLOW, __version__


def parser():
    p = argparse.ArgumentParser(
        prog="kinurig", description="An illustration-to-rig workshop for artists and agents."
    )
    p.add_argument(
        "--version", action="version", version=f"KinuRig {__version__} · workflow {WORKFLOW}"
    )
    cmds = p.add_subparsers(dest="cmd", required=True)

    def command(name, description):
        return cmds.add_parser(name, help=description, description=description)

    def project(q):
        q.add_argument("project", help="Model ID from kinurig list")

    def base(q):
        project(q)
        q.add_argument("--base", help="Revision ID to branch from (default: latest)")
        q.add_argument("--expected", help="Reject changes if the current head is different")
        q.add_argument("--note", default="", help="Revision summary")
        q.add_argument("--author", default="CLI")

    def consent(q):
        q.add_argument(
            "--allow-images",
            action="store_true",
            help="Allow sending artwork and prompts to the configured provider. Charges may apply.",
        )

    q = command("studio", "Start the local review room")
    q.add_argument("--port", type=int, default=8741)
    q.add_argument(
        "--ask-key", action="store_true", help="Read a session-only image key in this terminal"
    )
    q = command("doctor", "Report capabilities without reading out credentials or sending requests")
    q.add_argument(
        "--strict", action="store_true", help="Exit 2 when the complete 8.3.1 path is unavailable"
    )
    q = command("setup", "Prepare the required local Cubism viewer from a user-supplied SDK")
    q.add_argument("--sdk-zip", type=Path, required=True)
    command("list", "List models and revision heads")
    q = command("new", "Create a model from a registered layout, drawing or prompt")
    q.add_argument("name")
    q.add_argument("--mode", choices=["half_body", "full_body"], default="half_body")
    q.add_argument("--profile", choices=["dancer", "lively", "calm"], default="dancer")
    g = q.add_mutually_exclusive_group(required=True)
    g.add_argument("--layout", type=Path)
    g.add_argument("--image", type=Path)
    g.add_argument("--prompt")
    q.add_argument(
        "--spec", type=Path, help="JSON design settings for the supplied illustration or prompt"
    )
    consent(q)
    q.add_argument("--author", default="CLI")
    q = command("history", "Show ancestry, review threads and approvals")
    project(q)
    q = command("inspect", "Show layer IDs, material decisions, diagnostics and artifacts")
    project(q)
    q.add_argument("--revision")
    q.add_argument(
        "--turn-out",
        type=Path,
        help="Rerender native turn evidence in a fresh directory outside the library",
    )
    q = command("compare-turn", "Export fixed camera and reversal comparisons for two builds")
    project(q)
    q.add_argument("--revision", help="Candidate revision (default: latest)")
    q.add_argument("--previous", required=True, help="Baseline revision ID")
    q.add_argument("--previous-project", help="Baseline model ID if imported separately")
    q.add_argument("out", type=Path, help="New directory outside the private library")
    q = command("revise", "Create a new source revision without modifying the base")
    base(q)
    g = q.add_mutually_exclusive_group(required=True)
    g.add_argument("--layout", type=Path)
    g.add_argument("--image", type=Path)
    g.add_argument("--restore", action="store_true")
    g.add_argument("--material")
    g.add_argument("--replace", type=Path)
    q.add_argument("--layer", help="Required for --replace and --material")
    for name, help_text in [
        ("cut", "Confirm artwork and generate editable sources for review"),
        ("build", "Bind approved artwork or local layers and run delivery QA"),
    ]:
        q = command(name, help_text)
        base(q)
        consent(q)
        q.add_argument("--part-plan", type=Path)
    q = command("resume", "Resume the latest interrupted build or cut at the last saved step")
    project(q)
    consent(q)
    q = command("review", "Record a named decision or change request on a revision")
    project(q)
    q.add_argument("action", choices=["comment", "resolve", "reopen", "approve", "pass"])
    q.add_argument("--revision")
    q.add_argument("--author", required=True)
    q.add_argument("--layer")
    q.add_argument("--body", default="")
    q.add_argument("--thread")
    for name, desc in [
        ("plan", "Propose motion-aware cuts from a layout"),
        ("prepare", "Apply a reviewed plan into a fresh directory"),
        ("surface", "Assemble registered ownership drawings into source layers"),
        ("packet", "Export a layer for refinement"),
        ("refine", "Replace one layer with a registered fragment"),
    ]:
        q = command(name, desc)
        q.add_argument("layout", type=Path)
        if name in ("prepare", "surface", "refine"):
            q.add_argument("recipe", type=Path)
        if name in ("packet", "refine"):
            q.add_argument("--layer", required=True)
        q.add_argument("out", type=Path)
    return p


def run(a):
    from .engine.cubism_view.runtime import SDK, prepare_runtime
    from .engine.pipeline import write_json
    from .studio import store as db
    from .studio.inspection import inspect
    from .studio.production import recover, submit
    from .studio.requirements import capabilities

    cmd = a.cmd
    if cmd == "doctor":
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            browser = Path(pw.chromium.executable_path).is_file()
        return dict(
            workflow=WORKFLOW,
            **capabilities(),
            sdk_package=SDK,
            playwright_chromium=browser,
            home=str(db.library()),
        )
    if cmd == "setup":
        with tempfile.TemporaryDirectory() as tmp:
            prepare_runtime(Path(tmp) / "sdk", a.sdk_zip)
        return {"sdk": SDK, "installed": True}
    if cmd == "studio":
        import uvicorn

        from .studio.server import app

        db.check(1 <= a.port <= 65535)
        print(f"KinuRig  http://127.0.0.1:{a.port}", flush=True)
        uvicorn.run(
            app,
            host="127.0.0.1",
            port=a.port,
            proxy_headers=False,
            access_log=False,
            log_level="warning",
        )
        return
    if cmd == "list":
        return [
            {key: m[key] for key in ("id", "name", "mode", "head", "approved")}
            for m in db.projects()
        ]
    if cmd in ("plan", "prepare", "surface", "packet", "refine"):
        from .engine.artprep.motion_stack import assemble_surfaces
        from .engine.artprep.preflight import apply_motion, plan_motion
        from .engine.packaging.refinement import layer_packet, refine_layer

        db.check(not a.out.exists(), "output_exists")
        a.layout = a.layout.resolve()
        a.out = a.out.resolve()
        db.check(not a.out.is_relative_to(db.library() / "jobs"), "immutable")
        if cmd == "plan":
            write_json(a.out, plan_motion(a.layout))
        elif cmd == "prepare":
            apply_motion(a.layout, a.out, a.recipe.resolve())
        elif cmd == "surface":
            assemble_surfaces(a.layout, a.recipe.resolve(), a.out)
        elif cmd == "packet":
            a.out.write_bytes(layer_packet(a.layout, a.layer))
        elif cmd == "refine":
            refine_layer(a.layout, a.layer, a.recipe.resolve(), a.out)
        return {"output": str(a.out)}
    spec = None
    if cmd == "new":
        if a.spec:
            from .engine.models.schemas import CharacterSpec

            db.check(not a.layout, "bad_spec")
            settings = json.loads(a.spec.read_bytes())
            db.check(isinstance(settings, dict), "bad_spec")
            spec = CharacterSpec.model_validate(
                {
                    **settings,
                    "title": a.name,
                    "framing": a.mode,
                    "motion_profile": a.profile,
                    "identity": a.prompt or settings.get("identity") or a.name,
                }
            )
            db.check(not spec.style_reference_images, "bad_spec")
        if a.prompt is not None:
            db.check(a.allow_images, "consent")
            db.check(capabilities()["images"], "no_images")
        if a.layout:
            db.check(a.layout.name == "layout_manifest.json" and a.layout.is_file(), "bad_layout")
        if a.image:
            db.check(a.image.is_file(), "bad_image")
        m = db.new(a.name, a.mode, a.profile)
    else:
        m = db.get(a.project)
    head = m["head"]
    pid = m["id"]
    rid = getattr(a, "revision", None) or head

    def report_dir(folder):
        out = folder.resolve()
        db.check(not folder.is_symlink() and not out.exists(), "output_exists")
        db.check(not out.is_relative_to(db.library()), "immutable")
        return out

    if cmd == "history":
        return m
    if cmd == "inspect":
        result = dict(**inspect(m, rid), directory=str(db.job(rid)))
        if a.turn_out:
            from .engine.qa.turn_pair import inspect_turn

            db.check(
                result["native"] and result["revision"]["state"] in ("ready", "needs_review"),
                "unfinished",
            )
            result["turn_evidence"] = inspect_turn(
                db.job(rid), report_dir(a.turn_out), result["revision"]
            )
        return result
    if cmd == "compare-turn":
        from .engine.qa.turn_pair import compare_turns

        candidate = db.revision(m, rid)
        previous = db.revision(db.get(a.previous_project) if a.previous_project else m, a.previous)
        pair = (previous, candidate)
        db.check(rid != a.previous, "same_revision")
        db.check(
            all(
                rev["state"] in ("ready", "needs_review")
                and (db.job(rev["id"]) / "qa/native-view/cubism-view.json").is_file()
                for rev in pair
            ),
            "unfinished",
        )
        out = report_dir(a.out)
        labels = [f"v{rev['number']}   /   {rev['id']}" for rev in pair]
        try:
            return compare_turns(db.job(a.previous), db.job(rid), out, labels)
        except ValueError as exc:
            raise db.Problem("incompatible_turn_comparison") from exc
    if cmd == "review":
        updated = db.review(
            pid, rid, a.action, a.author, layer=a.layer, body=a.body, thread=a.thread, expected=head
        )
        return {"approved": updated["approved"], "revision": db.revision(updated, rid)}
    if cmd == "resume":
        recover(pid, head, a.allow_images)
        return db.revision(db.get(pid), head)
    base = getattr(a, "base", None) or head
    options = {"spec": spec}
    if cmd in ("new", "revise"):
        if a.layout:
            db.check(a.layout.is_file() and a.layout.name == "layout_manifest.json", "bad_layout")
            kind = "layout"
            options["layout"] = a.layout
        elif a.image:
            kind = "upload"
            options["file"] = a.image
        elif cmd == "new":
            kind = "draw"
            options["prompt"] = a.prompt
        elif a.restore:
            kind = "restore"
        else:
            db.check(a.layer, "layer_required")
            kind = "material" if a.material else "replace"
            options.update(layer=a.layer, material=a.material, file=a.replace)
    else:
        kind = "auto" if cmd == "build" and db.revision(m, base)["state"] == "art" else cmd
        db.check(not a.part_plan or kind in ("cut", "auto"), "invalid")
        options.update(part_plan=a.part_plan)
    rev = submit(
        pid,
        getattr(a, "expected", None) or head,
        kind,
        base=base,
        author=a.author,
        note=getattr(a, "note", ""),
        consent=getattr(a, "allow_images", False),
        **options,
    )
    return {
        "project": pid,
        "revision": rev["id"],
        "number": rev["number"],
        "state": rev["state"],
        "directory": str(db.job(rev["id"])),
    }


def app():
    os.umask(0o077)
    from .engine.config import isolate_credentials

    args = parser().parse_args()
    if args.cmd == "studio" and args.ask_key:
        import getpass
        import warnings

        if not sys.stdin.isatty():
            raise SystemExit("Run studio --ask-key in your own interactive terminal.")
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            try:
                key = getpass.getpass("Gemini API key (hidden, this session only): ").strip()
            except (getpass.GetPassWarning, EOFError, KeyboardInterrupt):
                raise SystemExit("Key entry cancelled.") from None
        if not key:
            raise SystemExit("Empty key. Start Studio without --ask-key for review only.")
        os.environ["GEMINI_API_KEY"] = key
        del key
    isolate_credentials()
    try:
        result = run(args)
        if result is not None:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.cmd == "doctor" and args.strict and not result["ready"]:
            sys.exit(2)
    except Exception as exc:
        from .studio.store import Problem

        code = exc.code if isinstance(exc, Problem) else type(exc).__name__
        hint = (
            "Run kinurig doctor and kinurig list. Use history PROJECT to inspect failed revisions."
        )
        if args.cmd == "compare-turn" or getattr(args, "turn_out", None):
            hint = {
                "immutable": "Choose a new output directory outside KINURIG_HOME.",
                "output_exists": "Choose a fresh output directory. Existing reports are preserved.",
                "same_revision": "Use history PROJECT to select two distinct builds.",
                "unfinished": "Choose completed builds with a native preview.",
                "incompatible_turn_comparison": (
                    "Check the artwork, registration, shared head angles and native export. "
                    "Use inspect PROJECT --revision BUILD --turn-out NEW_DIRECTORY on each build."
                ),
            }.get(code, hint)
        print(
            json.dumps(
                {
                    "error": code,
                    "cause": type(exc.__cause__).__name__ if exc.__cause__ else None,
                    "hint": hint,
                }
            ),
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    app()
