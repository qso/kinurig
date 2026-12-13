"""Write the editable raster representation of a layout."""

from collections import Counter
from pathlib import Path

from PIL import Image
from psd_tools import PSDImage
from psd_tools.api.layers import Group, PixelLayer
from psd_tools.constants import Tag

from kinurig.engine.models.schemas import LayoutLayer, LayoutManifest


def visible_in_neutral_pose(layer: LayoutLayer) -> bool:
    tags = {tag.lower() for tag in layer.tags}
    return (
        layer.visible
        and not layer.reference
        and (
            layer.variant is None
            or layer.variant.type == "none"
            or (layer.variant.type == "switch" and layer.variant.switch_id == 0)
        )
        and not {"eye", "closed"} <= tags
        and not {"mouth", "open"} <= tags
        and tags.isdisjoint({"tongue", "teeth"})
    )


def _label_separated_folders(parent):
    groups = [layer for layer in parent if layer.is_group()]
    totals = Counter(group.name for group in groups)
    occurrence = Counter()
    for group in groups:
        name = group.name
        occurrence[name] += 1
        if totals[name] > 1:
            # These runs straddle a different paint depth. Give the artist both
            # their subject and position in the stack without reordering pixels.
            subject = f" · {group[0].name}" if len(group) == 1 and group[0].is_group() else ""
            suffix = f" [{occurrence[name]}/{totals[name]}]"
            group.name = (name + subject)[: 255 - len(suffix)] + suffix
        _label_separated_folders(group)


def build_editable_psd(manifest: LayoutManifest, manifest_dir: Path, out_psd: Path) -> Path:
    psd = PSDImage.new("RGBA", (manifest.canvas.width, manifest.canvas.height))
    psd.background_color = None
    properties = {g.path: g for g in manifest.groups}
    # Re-open a group when its layers are non-contiguous, preserving painter's order.
    branch = []
    for entry in manifest.layers:
        names = entry.group.split("/") if entry.group else []
        parent = psd
        for depth, name in enumerate(names):
            if depth >= len(branch) or branch[depth].name != name:
                group = Group.new(parent)
                group.name = name
                props = properties.get("/".join(names[: depth + 1]))
                if props:
                    group.visible = props.visible
                    group.opacity = round(255 * props.opacity)
                branch[depth:] = [group]
            parent = branch[depth]
        del branch[len(names) :]
        rect = entry.rect
        with Image.open(manifest_dir / entry.image.path) as src:
            image = src.convert("RGBA").resize(
                (max(1, round(rect.width)), max(1, round(rect.height))), Image.Resampling.LANCZOS
            )
        layer = PixelLayer.frompil(image, parent, top=round(rect.top), left=round(rect.left))
        layer.name = entry.name
        layer.opacity = round(entry.opacity * 255)
        layer.visible = visible_in_neutral_pose(entry)
    _label_separated_folders(psd)
    # Tell merged-preview readers that the fourth channel is transparency.
    psd.tagged_blocks.set_data(Tag.SAVING_MERGED_TRANSPARENCY)
    psd.save(out_psd)
    return out_psd
