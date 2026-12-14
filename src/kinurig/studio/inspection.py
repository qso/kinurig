"""Read-only source inspection and evaluated Web mesh samples."""

import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

from PIL import Image

from ..engine.models.schemas import LayoutManifest
from ..engine.packaging.psd_builder import visible_in_neutral_pose
from ..engine.pipeline import SOURCE, TARGETS
from ..engine.rigging.material_motion import classify, read_materials
from ..engine.rigging.part_controls import describe
from .production import MANIFEST, fingerprint
from .store import check, job, read, revision

ARTIFACTS = {
    "layers.zip": "layers.zip",
    "sources.zip": "sources.zip",
    "psd": SOURCE + "/character.psd",
    "cubism.zip": "cubism.zip",
    "vtube.zip": "vtube.zip",
    "web.zip": "web.zip",
    "layout": SOURCE + "/" + MANIFEST,
    "rig": SOURCE + "/character.psd2live",
    "acting": "qa/acting-review.json",
    "turn-sheet": "qa/native-turn-review.png",
    "turn-check": "qa/native-turn-review.json",
    "edit-index": "qa/edit-map.csv",
    "edit-map": "qa/edit-map.json",
    "edge-matte": SOURCE + "/edge-matte.json",
    "strand-check": "qa/strand-projection.json",
    "detail": SOURCE + "/portrait-detail.json",
    "poses": "qa/poses.png",
    "restack": "qa/restack.png",
    "cuts": "qa/portrait-cuts.json",
    "eyes": "qa/eyes.png",
    "diagonal": "qa/diagonal.png",
    "pitch": "qa/review-pitch.png",
    "motion": "qa/review-motion.png",
    "manifest": "manifest.json",
    "surface": SOURCE + "/motion-surfaces.json",
    "preflight": "preflight.json",
}


def sample_geometry(root, out):
    """Use stable binding IDs first. Unambiguous names only cover older compiler exports."""
    folder = root / TARGETS["web"]
    data = json.loads(
        subprocess.check_output(
            ["node", Path(__file__).with_name("sample_mesh.cjs"), folder], timeout=120
        )
    )
    rows = read(root / SOURCE / MANIFEST)["layers"]
    named = [r for r in data if not r["id"].startswith("modifier:")]
    counts = Counter(r["name"] for r in named)
    sources = Counter(r["name"] for r in rows if not r.get("reference"))
    ids = {r["name"]: r["id"] for r in rows if not r.get("reference") and sources[r["name"]] == 1}
    state = read(root / "job.json")
    features = state["rig_features"]
    ownership = dict(features.get("part_groups", {}))
    ownership.update(features.get("material_motion", {}).get("surfaces", {}))
    controls = {row["mesh"]: row for row in state.get("part_controls", []) if row.get("mesh")}
    source_ids = {r["id"] for r in rows if not r.get("reference")}
    obj = {"format": 1, "model_sha256": fingerprint(folder / "character.p2lrt"), "layers": {}}
    matches = []
    for record in named:
        mesh = record["id"]
        source = ownership.get(mesh, controls.get(mesh, {})).get("layer")
        if not source and counts[record["name"]] == 1:
            source = ids.get(record["name"])
        if source in source_ids:
            matches.append(
                (source, {**record, "parameter": controls.get(mesh, {}).get("parameter")})
            )
    unique = Counter(k for k, _ in matches)
    obj["layers"] = {k: rec for k, rec in matches if unique[k] == 1}
    obj["unmapped"] = sorted(source_ids - set(obj["layers"]))
    out.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")
    return len(obj["layers"])


def geometry(rev):
    root = job(rev["id"])
    return root / "geometry.json"


def manifest_rows(root):
    folder = root / SOURCE
    doc = LayoutManifest.model_validate_json((folder / MANIFEST).read_bytes())
    layers = [layer for layer in doc.layers if not layer.reference]
    rows = [row.model_dump(exclude_none=True) for row in layers]
    materials = read_materials(rows, folder)
    groups = {g.path: g for g in doc.groups}
    surface = folder / "motion-surfaces.json"
    labels = read(surface).get("labels", {}) if surface.is_file() else {}
    state = read(root / "job.json") if (root / "job.json").is_file() else {}
    controls = {c["layer"]: c for c in state.get("part_controls", []) if c.get("layer")}
    result = []
    for index, (layer, r) in enumerate(zip(layers, rows, strict=True)):
        key = layer.id
        kind = describe(r)
        ctrl = {"profile": kind[-1]} if kind else {}
        mat = materials.get(key) or classify(r, ctrl)
        ink = fingerprint(folder / layer.image.path)
        opacity = layer.opacity
        parts = (layer.group or "").split("/")
        for i in range(1, len(parts) + 1):
            group = groups.get("/".join(parts[:i]))
            if group:
                opacity *= group.opacity if group.visible else 0
        props = dict(
            id=key,
            name=layer.name,
            group=layer.group or "",
            tags=layer.tags,
            material=mat,
            rect=r["rect"],
            size=[layer.image.width, layer.image.height],
            visible=visible_in_neutral_pose(layer) and opacity > 0,
            opacity=opacity,
            variant=r.get("variant"),
            ink=ink,
        )
        digest = hashlib.sha256(json.dumps(props, sort_keys=True).encode()).hexdigest()
        # Display metadata must never affect revision identity or binding keys.
        control = controls.get(key, {})
        label = labels.get(key) or control.get("label")
        result.append(
            dict(
                **props,
                digest=digest,
                explicit=key in materials,
                order=index,
                art_label=label if isinstance(label, str) else None,
                control_profile=control.get("profile"),
                parameter=control.get("parameter"),
            )
        )
    return doc.canvas.model_dump(), result


def layer_file(root, key):
    folder = root / SOURCE
    row = next(
        (
            r
            for r in read(folder / MANIFEST)["layers"]
            if r.get("id") == key and not r.get("reference")
        ),
        None,
    )
    check(row, "not_found", 404)
    return row, (folder / row["image"]["path"])


def inspect(model, rid):
    rev = revision(model, rid)
    root = job(rid)
    state = read(root / "job.json") if (root / "job.json").is_file() else {}
    result = dict(
        revision=rev,
        stage=state.get("stage", ""),
        steps=state.get("steps", []),
        layers=[],
        canvas=None,
        artifacts=[],
        native=False,
        geometry=False,
        issues=[],
        preview=False,
    )
    if rev["state"] in ("working", "failed"):
        return result
    result.update(
        preview=(root / "preview.png").is_file(),
        geometry=geometry(rev).is_file(),
        native=(root / "qa/native-view/cubism-view.json").is_file(),
        artifacts=[key for key, path in ARTIFACTS.items() if (root / path).is_file()],
    )
    detail = root / SOURCE / "portrait-detail.json"
    if detail.is_file():
        result["native_portrait"] = read(detail).get("reason") == "native_requested"
    if (root / SOURCE / MANIFEST).is_file():
        result["canvas"], result["layers"] = manifest_rows(root)
        # Display-only evidence must stay outside the artwork digest. Never
        # carry an index from an older drawing into a new source revision.
        index = root / "qa/edit-map.json"
        if state.get("qa", {}).get("edit_map", {}).get("matched") and index.is_file():
            controls = {}
            for row in read(index).get("items", []):
                if row.get("topology"):
                    controls[row["layer"]] = {
                        k: row.get(k)
                        for k in ("mesh", "axes", "inherited", "physics", "delivered_density")
                    }
            for layer in result["layers"]:
                if layer["id"] in controls:
                    layer["binding"] = controls[layer["id"]]
    elif result["preview"]:
        with Image.open(root / "preview.png") as im:
            result["canvas"] = dict(width=im.width, height=im.height)
    if (root / "qa/acting-review.json").is_file():
        replay = read(root / "qa/acting-review.json")
        result["replay"] = {
            k: replay.get(k) for k in ("samples", "status", "reason", "hz", "sha256")
        }
        result["issues"].extend(replay.get("issues", []))
    result["issues"].extend(state.get("qa", {}).get("issues", []))
    result["issues"] = list(dict.fromkeys(result["issues"]))
    result["qa"] = {
        k: state.get("qa", {}).get(k)
        for k in ("passed", "foreground_match_pct", "export_losses", "turn_review", "strand_review")
    }
    result["losses"] = {}
    for key in ("cubism", "vtube", "web"):
        for report in (root / TARGETS[key]).rglob("*.report.json"):
            counts = Counter(
                (e.get("feature", "?"), e.get("handling", "?"))
                for e in read(report).get("losses", [])
            )
            result["losses"][key] = [
                dict(feature=f, handling=h, count=n) for (f, h), n in counts.items()
            ]
    preflight = root / "preflight.json"
    result["preflight"] = state.get("surface_review", [])
    if not result["preflight"] and (root / SOURCE / "motion-surfaces.json").is_file():
        surface = read(root / SOURCE / "motion-surfaces.json")
        result["preflight"] = surface.get("plan", {}).get("review", []) + surface.get(
            "articulation", {}
        ).get("review", [])
    if preflight.exists():
        checks = read(preflight)
        result["preflight"] = checks["plan"]["review"] + checks["articulation"]["review"]
    return result
