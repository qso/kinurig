"""Tests for PSD2Live `psd2live-layout` v1 schema and on-disk validator."""

from pathlib import Path

import pytest
from PIL import Image
from pydantic import ValidationError

from kinurig.engine.models.schemas import (
    CanvasSize,
    LayoutGroup,
    LayoutImageRef,
    LayoutLayer,
    LayoutManifest,
    LayoutRect,
    LayoutVariant,
)
from kinurig.engine.packaging.layout_manifest import (
    validate_layout_manifest_on_disk,
    write_layout_manifest,
)


def _save_png(path: Path, size: tuple[int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", size, (255, 255, 255, 255)).save(path)


def test_valid_high_density_layout_manifest(tmp_path: Path) -> None:
    _save_png(tmp_path / "source.png", (1024, 1536))
    _save_png(tmp_path / "parts/eyewhite_l.png", (120, 80))
    _save_png(tmp_path / "parts/mouth_open.png", (160, 90))

    manifest = LayoutManifest(
        name="sakura_fox",
        canvas=CanvasSize(width=1024, height=1536),
        groups=[LayoutGroup(path="head/eyes")],
        layers=[
            LayoutLayer(
                name="source",
                image=LayoutImageRef(path="source.png", width=1024, height=1536),
                rect=LayoutRect(left=0, top=0, width=1024, height=1536),
                reference=True,
                opacity=0.5,
            ),
            LayoutLayer(
                id="eyewhite_l",
                name="eyewhite L",
                group="head/eyes",
                image=LayoutImageRef(path="parts/eyewhite_l.png", width=120, height=80),
                rect=LayoutRect(left=540.5, top=420.25, width=60.0, height=40.0),  # 2x density
                tags=["eye", "white", "left"],
            ),
            LayoutLayer(
                id="mouth_open",
                name="mouth open",
                group="head",
                image=LayoutImageRef(path="parts/mouth_open.png", width=160, height=90),
                rect=LayoutRect(left=480.0, top=520.0, width=80.0, height=45.0),
                tags=["mouth", "open"],
                variant=LayoutVariant(type="toggle", parameter="ParamMouthOpenY"),
            ),
        ],
    )

    manifest_path = write_layout_manifest(manifest, tmp_path / "layout_manifest.json")
    parsed, errors = validate_layout_manifest_on_disk(manifest_path)
    assert parsed.name == "sakura_fox"
    assert errors == []


def test_rejects_conflicting_left_right_tags() -> None:
    with pytest.raises(ValidationError, match="both 'left' and 'right'"):
        LayoutLayer(
            name="bad_eye",
            image=LayoutImageRef(path="parts/eye.png", width=64, height=64),
            rect=LayoutRect(left=0, top=0, width=64, height=64),
            tags=["eye", "white", "left", "right"],
        )


def test_rejects_path_traversal() -> None:
    with pytest.raises(ValidationError, match="forbidden segment"):
        LayoutImageRef(path="../escape.png", width=64, height=64)


def test_detects_raster_dimension_mismatch(tmp_path: Path) -> None:
    _save_png(tmp_path / "parts/eyewhite_l.png", (100, 80))
    _save_png(tmp_path / "parts/mouth_open.png", (160, 90))
    manifest = LayoutManifest(
        canvas=CanvasSize(width=1024, height=1024),
        layers=[
            LayoutLayer(
                name="eyewhite L",
                image=LayoutImageRef(path="parts/eyewhite_l.png", width=120, height=80),
                rect=LayoutRect(left=0, top=0, width=60, height=40),
                tags=["eye", "white", "left"],
            ),
            LayoutLayer(
                name="mouth open",
                image=LayoutImageRef(path="parts/mouth_open.png", width=160, height=90),
                rect=LayoutRect(left=0, top=0, width=80, height=45),
                tags=["mouth", "open"],
            ),
        ],
    )
    manifest_path = write_layout_manifest(manifest, tmp_path / "layout_manifest.json")
    _, errors = validate_layout_manifest_on_disk(manifest_path)
    assert any("100x80 pixels" in e for e in errors)
