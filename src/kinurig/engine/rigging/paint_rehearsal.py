"""Reuse an approved rig when a registered paint correction preserves the layer structure."""

import asyncio
import hashlib
import json

from PIL import Image

from ..models.schemas import LayoutManifest
from ..pipeline import SOURCE, read_job
from .paint_update import update_paint
from .psd2live_mcp import Psd2LiveMcpSession


def _rgba(path):
    with Image.open(path) as image:
        return hashlib.sha256(image.convert("RGBA").tobytes()).hexdigest()


def registered_changes(previous, revised, proof, work):
    """Compare render order, registration and the actual pixels on both sides of the edit."""
    old = LayoutManifest.model_validate_json(previous.read_bytes())
    new = LayoutManifest.model_validate_json(revised.read_bytes())
    retired = set(proof.get("removed_layer_ids", ()))
    expected = proof.get("published_layout_rgba_sha256", {})
    if not expected or proof.get("status") != "pass" or proof.get("unexplained_residuals"):
        return None
    old_layers = [layer for layer in old.layers if layer.id not in retired]
    if old.canvas != new.canvas or old.groups != new.groups or len(old_layers) != len(new.layers):
        return None
    if retired != {layer.id for layer in old.layers if layer.id in retired and not layer.reference}:
        return None
    changes = {}
    for a, b in zip(old_layers, new.layers, strict=True):
        # Import can normalize filenames. Density, registration, ordering and tags must be identical.
        omit = {"image": {"path"}}
        if a.model_dump(exclude=omit) != b.model_dump(exclude=omit):
            return None
        before, after = previous.parent / a.image.path, revised.parent / b.image.path
        if _rgba(before) == (new_sha := _rgba(after)):
            continue
        if b.reference or not b.id or expected.get(b.id) != new_sha:
            return None
        changes[b.id] = after
    if not changes:
        return None
    for i, layer in enumerate(old.layers):
        if layer.id in retired:
            transparent = work / f"retired-{i}.png"
            Image.new("RGBA", (layer.image.width, layer.image.height)).save(transparent)
            changes[layer.id] = transparent
    return changes


async def rehearse_registered_paint(cfg, prior, revised, work):
    """Return the standard bind result so all exports run through their usual verification."""
    from ..pipeline import write_json

    previous = prior / SOURCE / "layout_manifest.json"
    project = previous.with_name("character.psd2live")
    evidence = prior / "qa/layers.json"
    proof_path = revised.parent / "drapery-ownership.json"
    if revised.with_name("backing-plates.json").is_file():
        proof_path = revised.with_name("backing-plates.json")
    if any(not file.is_file() for file in (previous, project, evidence, proof_path)):
        return None
    for name in ("pose-packs.json", "expression-art.json"):
        before, after = previous.with_name(name), revised.with_name(name)
        if before.is_file() != after.is_file() or (
            before.is_file() and json.loads(before.read_bytes()) != json.loads(after.read_bytes())
        ):
            return None
    folder = work / "registered-paint"
    folder.mkdir()
    state = read_job(prior)
    if proof_path.name == "backing-plates.json":
        from ..artprep.occlusion import verify_backings

        proof = verify_backings(revised)
        # A new silhouette may require a new mesh even at the same raster size.
        # Only a colour correction on a proven, unchanged rig is eligible here.
        if state.get("motion_profile") != cfg.rigging.motion_profile:
            return None
        # Replacing a source raster can invalidate a mesh-point modifier on
        # another layer. Regenerate edited meshes and their parent cages.
        material = state.get("rig_features", {}).get("material_motion", {})
        if material.get("follow_through", {}).get("mesh_flow") or material.get("articulated"):
            return None
    else:
        proof = json.loads(proof_path.read_bytes())
    changes = await asyncio.to_thread(registered_changes, previous, revised, proof, folder)
    if changes is None:
        return None
    if proof_path.name == "backing-plates.json":
        old = LayoutManifest.model_validate_json(previous.read_bytes())
        for layer in old.layers:
            if layer.id in changes:
                with (
                    Image.open(previous.parent / layer.image.path) as a,
                    Image.open(changes[layer.id]) as b,
                ):
                    if (
                        a.convert("RGBA").getchannel("A").tobytes()
                        != b.convert("RGBA").getchannel("A").tobytes()
                    ):
                        return None
    controls = state.get("part_controls", [])
    target = folder / "character.psd2live"
    verification = await update_paint(
        project, changes, target, controls=controls, config=cfg.rigging
    )
    info = json.loads(evidence.read_bytes())
    removed = set(proof.get("removed_layer_ids", ()))
    info["items"] = [item for item in info["items"] if item.get("id") not in removed]
    info["total"] = len(info["items"])
    info["part_controls"] = [c for c in controls if c["layer"] not in removed]
    info["motion"] = state.get("motion", {})
    info["rig_features"]["registered_paint_revision"] = verification["revision"]
    info["face_rehearsal"] = {
        "previous_project_sha256": hashlib.sha256(project.read_bytes()).hexdigest(),
        "calibrated_source_sha256": verification["project_sha256"],
        "geometry_verification": "qa/registered-paint.json",
    }
    async with Psd2LiveMcpSession(cfg.rigging, folder / "pose-store") as session:
        await session.write("project", {"path": str(target)}, op="open")
        canvas = json.loads(revised.read_bytes())["canvas"]
        await session.render_pose_sheets(canvas, info["items"], folder / "poses.png")
    write_json(folder / "registered-paint.json", verification)
    return folder, info
