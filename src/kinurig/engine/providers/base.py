"""Abstract base interfaces for pluggable AI providers."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from kinurig.engine.models.schemas import ArtifactCost


def write_receipt(directory: Path, cost: ArtifactCost):
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{cost.request_id}.json"
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as f:
        f.write(cost.model_dump_json(indent=2))
    Path(f.name).replace(target)


@dataclass(slots=True)
class ImageArtifact:
    path: Path
    width: int
    height: int
    mime_type: str = "image/png"
    cost: ArtifactCost | None = None
    interaction_id: str | None = None


class CharacterArtProvider(Protocol):
    async def generate_transparent_character(
        self, prompt: str, out_path: Path, aspect_ratio: str = "3:4", size: str = "2K"
    ) -> ImageArtifact: ...


class LayerDecompProvider(Protocol):
    async def decompose_layers(
        self,
        image_path: Path,
        layer_descriptions: list[str],
        out_dir: Path,
        prefix: str,
        size: str = "2K",
    ) -> list[ImageArtifact]: ...


class ExpressionVariantProvider(Protocol):
    async def edit_expression(
        self,
        head_image_path: Path,
        instruction: str,
        out_path: Path,
        size: str = "1K",
    ) -> ImageArtifact: ...
