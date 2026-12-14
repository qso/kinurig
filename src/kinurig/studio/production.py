"""The same revision pipeline serves the CLI, the agent skill and the review room."""

import asyncio
import hashlib
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

from ..engine.config import load_config, resolve_gemini_api_key
from ..engine.models.schemas import CharacterSpec
from ..engine.packaging.layout_manifest import validate_layout_manifest_on_disk
from ..engine.packaging.psd_builder import build_editable_psd, visible_in_neutral_pose
from ..engine.pipeline import (
    SOURCE,
    Live2DPipeline,
    create_job,
    import_layout,
    read_job,
    write_delivery,
    write_json,
)
from ..engine.providers import provider_for
from ..engine.rigging.material_motion import MATERIALS
from . import store as db
from .requirements import require
from .store import Problem, check, job, read

MANIFEST = "layout_manifest.json"
PAID = {"draw", "cut", "auto"}
COMPILE = {"build", "auto"}


def fingerprint(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def normalize(file, dest, size=None):
    with Image.open(file, formats=["PNG", "JPEG", "WEBP"]) as im:
        check(
            im.width * im.height <= 16_000_000 and not getattr(im, "is_animated", False),
            "bad_image",
        )
        rgba = ImageOps.exif_transpose(im).convert("RGBA")
        check(
            rgba.getbbox() and (not size or (rgba.size == size and im.format == "PNG")), "bad_image"
        )
        rgba.info.clear()
        rgba.save(dest, format="PNG")


def render_source(root, *, package=True):
    """Neutral raster, source fingerprint and export. Never execute imported files."""
    folder = root / SOURCE
    m, errors = validate_layout_manifest_on_disk(folder / MANIFEST)
    check(not errors, "bad_layout")
    flat = Image.new("RGBA", (m.canvas.width, m.canvas.height))
    ids = set()
    groups = {g.path: g for g in m.groups}
    for i, row in enumerate(m.layers):
        if row.reference:
            continue
        check(row.id and row.id not in ids, "layer_ids")
        ids.add(row.id)
        if not visible_in_neutral_pose(row):
            continue
        alpha = row.opacity
        parts = (row.group or "").split("/")
        for depth in range(1, len(parts) + 1):
            group = groups.get("/".join(parts[:depth]))
            if group:
                alpha *= group.opacity if group.visible else 0
        if not alpha:
            continue
        with Image.open(folder / row.image.path) as im:
            img = im.convert("RGBA").resize(
                (max(1, round(row.rect.width)), max(1, round(row.rect.height))),
                Image.Resampling.LANCZOS,
            )
        if alpha != 1:
            img.putalpha(img.getchannel("A").point(lambda a: a * alpha))
        flat.alpha_composite(img, (round(row.rect.left), round(row.rect.top)))
    flat.save(root / "preview.png")
    if package:
        if not (folder / "character.psd").exists():
            build_editable_psd(m, folder, folder / "character.psd")
        with zipfile.ZipFile(root / "layers.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for path in sorted(folder.rglob("*")):
                if path.is_file() and path.suffix.lower() in {".png", ".json", ".psd"}:
                    z.write(path, path.relative_to(folder))


def source_copy(folder, dest):
    path = import_layout(folder / MANIFEST, dest)
    m = read(path)
    check(all(row.get("id") for row in m["layers"] if not row.get("reference")), "layer_ids")
    from ..engine.rigging.material_motion import read_materials

    read_materials(m["layers"], dest)
    return path


def checkpoint(root):
    render_source(root)
    state = read_job(root)
    state.update(steps=["source"], status="source", stage="Source review")
    write_json(root / "job.json", state)


def submit(
    pid,
    expected,
    kind,
    *,
    base=None,
    author="Studio",
    note="",
    file=None,
    layout=None,
    layer=None,
    material=None,
    prompt="",
    consent=False,
    background=False,
    part_plan=None,
    spec=None,
):
    check(
        kind
        in {"upload", "layout", "restore", "material", "replace", "draw", "cut", "build", "auto"}
    )
    cfg = load_config()
    if kind in PAID:
        check(consent is True, "consent")
    require(kind)
    m = db.get(pid)
    if kind in ("upload", "draw", "layout"):
        if base:
            db.revision(m, base)
    else:
        check(base, "no_source")
        prev = db.revision(m, base)
        if kind in ("cut", "auto"):
            check(prev["state"] == "art", "no_art")
        elif kind != "restore":
            check((job(base) / SOURCE / MANIFEST).is_file(), "no_source")
    if kind == "draw":
        prompt = db.text(prompt, 8000)
    if (
        spec is None
        and base
        and kind not in ("upload", "layout")
        and (job(base) / "character_spec.json").is_file()
    ):
        spec = CharacterSpec.model_validate_json((job(base) / "character_spec.json").read_bytes())
    if spec:
        check((spec.framing, spec.motion_profile) == (m["mode"], m["profile"]), "bad_spec")
        check(not spec.style_reference_images, "bad_spec")
    if not spec and kind in PAID:
        spec = CharacterSpec(
            title=m["name"],
            identity=prompt or m["name"],
            framing=m["mode"],
            motion_profile=m["profile"],
        )
    if kind == "material":
        check(material in MATERIALS)
    if kind in ("material", "replace"):
        row = next(
            (
                r
                for r in read(job(base) / SOURCE / MANIFEST)["layers"]
                if r.get("id") == layer and not r.get("reference")
            ),
            None,
        )
        check(row, "not_found", 404)
    rev = db.reserve(pid, expected, kind, base=base, note=note, author=author)
    rid = rev["id"]
    try:
        root = create_job(
            cfg,
            rid,
            title=m["name"],
            mode=m["mode"],
            motion_profile=m["profile"],
            auto=kind in ("auto", "cut"),
            part_plan=part_plan,
            scene_prompt=spec.scene.prompt if spec else "",
        )
        if kind in ("auto", "cut"):
            state = read_job(root)
            state["portrait_mode"] = cfg.routing.portrait_detail
            write_json(root / "job.json", state)
        if spec:
            write_json(root / "character_spec.json", spec.model_dump())
            if (
                kind in ("build", "restore", "material", "replace")
                and base
                and (job(base) / "input.png").exists()
            ):
                shutil.copyfile(job(base) / "input.png", root / "input.png")
                state = read_job(root)
                state["draft"] = dict(
                    confirmed=prev["state"] != "art", sha256=fingerprint(root / "input.png")
                )
                write_json(root / "job.json", state)
            if base and (job(base) / "scene_layers").is_dir():
                shutil.copytree(job(base) / "scene_layers", root / "scene_layers")
        if kind == "upload":
            normalize(file, root / "input.png")
            shutil.copyfile(root / "input.png", root / "preview.png")
            db.finish(pid, rid, "art")
        elif kind == "restore" and prev["state"] == "art":
            for n in ("input.png", "preview.png"):
                shutil.copyfile(job(base) / n, root / n)
            db.finish(pid, rid, "art")
        elif kind in ("layout", "restore", "material", "replace"):
            if kind == "layout":
                path = source_copy(Path(layout).resolve().parent, root / SOURCE)
            else:
                path = source_copy(job(base) / SOURCE, root / SOURCE)
            if kind == "material":
                target = path.with_name("motion-materials.json")
                materials = read(target) if target.exists() else {}
                materials[layer] = material
                write_json(target, materials)
            if kind == "replace":
                data = read(path)
                plate = next(r for r in data["layers"] if r.get("id") == layer)
                img = plate["image"]
                normalize(file, path.parent / img["path"], (img["width"], img["height"]))
                # Re-run paint checks at bind time. Never reuse proof of old pixels.
                for name in (
                    "refinement-qa",
                    "split-fidelity",
                    "source-paint",
                    "eye-paint",
                    "portrait-detail",
                    "edge-matte",
                    "face-finish",
                    "rear-curtain-fidelity",
                ):
                    path.with_name(name + ".json").unlink(missing_ok=True)
            checkpoint(root)
            db.finish(pid, rid, "source")
        else:
            if kind in PAID:
                if kind != "draw":
                    shutil.copyfile(job(base) / "input.png", root / "input.png")
                    state = read_job(root)
                    state["draft"] = dict(confirmed=True, sha256=fingerprint(root / "input.png"))
                    write_json(root / "job.json", state)
            if background:
                env = dict(os.environ)
                env.pop("GEMINI_API_KEY", None)
                if kind in PAID:
                    env["GEMINI_API_KEY"] = resolve_gemini_api_key(cfg.providers.nano_banana3)
                subprocess.Popen(
                    [sys.executable, "-m", "kinurig.studio.worker", pid, rid],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
            else:
                execute(pid, rid)
    except Exception as exc:
        if db.revision(db.get(pid), rid)["state"] == "working":
            db.finish(pid, rid, "failed", getattr(exc, "code", None) or type(exc).__name__)
        if isinstance(exc, Problem):
            raise
        raise Problem("failed") from exc
    return db.revision(db.get(pid), rid)


def execute(pid, rid):
    root = job(rid)
    with db.locked(root / ".worker", wait=False):
        m = db.get(pid)
        rev = db.revision(m, rid)
        check(rev["state"] == "working", "stale", 409)
        kind = rev["kind"]
        cfg = load_config()
        cfg.rigging.motion_profile = m["profile"]
        try:
            if kind == "draw":
                spec = CharacterSpec.model_validate_json(
                    (root / "character_spec.json").read_bytes()
                )
                art = provider_for(cfg, root / "work/generation/usage")
                asyncio.run(
                    art.generate_transparent_character(
                        spec.artwork_prompt(),
                        root / "input.png",
                        "2:3" if spec.framing == "full_body" else "3:4",
                    )
                )
                shutil.copyfile(root / "input.png", root / "preview.png")
                db.finish(pid, rid, "art")
                return
            layout = None
            if kind == "build" and not (root / SOURCE).is_dir():
                folder = root / "staging"
                if folder.exists():
                    shutil.rmtree(folder)
                layout = source_copy(job(rev["parent"]) / SOURCE, folder)
                # A cut layout already carries joint-local coordinates and ownership.
                if m["profile"] == "dancer" and not (folder / "motion-surfaces.json").is_file():
                    from ..engine.artprep.preflight import prepare_motion

                    report = prepare_motion(layout)
                    write_json(root / "preflight.json", report)
            state = asyncio.run(Live2DPipeline(cfg).build(root, layout, source_only=kind == "cut"))
            render_source(root, package=kind == "cut")
            if kind in COMPILE:
                from ..engine.qa.acting_review import audit_delivery
                from .inspection import sample_geometry

                check(sample_geometry(root, root / "geometry.json") > 0, "no_topology")
                state["stage"] = "Native replay"
                write_json(root / "job.json", state)
                report_path = root / "qa/acting-review.json"
                result = (
                    read(report_path) if report_path.is_file() else audit_delivery(root, cfg, [])
                )
                write_json(report_path, result)
                check(
                    result.get("status") in {"pass", "review"} and result.get("samples"),
                    "no_replay",
                )
                if result["status"] != "pass":
                    state["status"] = "needs_review"
                state["stage"] = "Review"
                state["acting_review"] = result["status"]
                write_delivery(root, state)
                write_json(root / "job.json", state)
            db.finish(pid, rid, state["status"])
        except BaseException as exc:
            db.finish(pid, rid, "failed", type(exc).__name__)
            raise


def recover(pid, rid, consent=False):
    """Recover an interrupted job in place only until its first successful snapshot."""
    rev = db.revision(db.get(pid), rid)
    if rev["kind"] in ("auto", "cut"):
        selected = read_job(job(rid)).get("portrait_mode", "required")
        check(load_config().routing.portrait_detail == selected, "portrait_mode_changed")
    require(rev["kind"])
    check(rev["kind"] in ("auto", "cut", "build"), "invalid")
    check(rev["kind"] == "build" or consent, "consent")
    with db.locked(job(rid) / ".worker", wait=False), db.edit(pid) as model:
        rev = db.revision(model, rid)
        check(rid == model["head"] and rev["state"] in ("working", "failed"), "stale", 409)
        rev.update(state="working", error=None)
    execute(pid, rid)
