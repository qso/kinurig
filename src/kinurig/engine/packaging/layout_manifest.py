"""Strict builder and validator for PSD2Live `psd2live-layout` v1 manifests."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from kinurig.engine.models.schemas import LayoutManifest


def write_layout_manifest(manifest: LayoutManifest, manifest_path: Path) -> Path:
    """Serialize a validated LayoutManifest to UTF-8 JSON (omitting unset optional fields)."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = manifest.model_dump(mode="json", exclude_none=True)
    manifest_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def validate_layout_manifest_on_disk(manifest_path: Path) -> tuple[LayoutManifest, list[str]]:
    """Validate JSON schema AND verify every referenced image exists with exact pixel dimensions.

    Mirrors PSD2Live's strict import contract (LAYOUT_MANIFEST.md):
    any mismatch between declared image width/height and actual raster dimensions is rejected.
    """
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = LayoutManifest.model_validate(raw)
    root = manifest_path.parent
    errors: list[str] = []

    has_eyewhite = False
    has_open_mouth = False

    for idx, layer in enumerate(manifest.layers):
        scene_words = {"background", "bg", "背景", "scene_layers", "bg_far", "bg_mid", "fg_ambient"}
        layer_terms = {
            t.lower() for t in [layer.name, *layer.tags, *(layer.group or "").split("/")]
        }
        if not layer.reference and scene_words & layer_terms:
            errors.append(f"layers[{idx}]: wallpaper scene belongs in scene_layers/")
        img_path = (root / layer.image.path).resolve()
        try:
            img_path.relative_to(root.resolve())
        except ValueError:
            errors.append(f"layers[{idx}]: path escapes manifest root: {layer.image.path}")
            continue

        if not img_path.exists():
            errors.append(f"layers[{idx}]: missing image file: {layer.image.path}")
            continue

        with Image.open(img_path) as im:
            w, h = im.size
        if (w, h) != (layer.image.width, layer.image.height):
            errors.append(
                f"layers[{idx}]: {layer.image.path} is {w}x{h} pixels, "
                f"manifest declares {layer.image.width}x{layer.image.height}"
            )

        tag_set = {t.lower() for t in layer.tags}
        if not layer.reference:
            if {"eye", "white"}.issubset(tag_set):
                has_eyewhite = True
            if {"mouth", "open"}.issubset(tag_set):
                has_open_mouth = True

    if not has_eyewhite:
        errors.append(
            "Semantic check: no non-reference layer tagged ['eye', 'white']; "
            "PSD2Live modern EyeFitting will degrade to legacy mode."
        )
    if not has_open_mouth:
        errors.append(
            "Semantic check: no non-reference layer tagged ['mouth', 'open']; "
            "PSD2Live modern MouthFitting requires open-mouth artwork."
        )

    return manifest, errors
