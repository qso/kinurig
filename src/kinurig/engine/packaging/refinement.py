"""Replace one ordered layout layer with an artist's locally registered sub-layout."""

import hashlib
import json
from io import BytesIO
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from kinurig.engine.models.schemas import LayoutGroup, LayoutManifest, LayoutRect
from kinurig.engine.packaging.layout_manifest import (
    validate_layout_manifest_on_disk,
    write_layout_manifest,
)
from kinurig.engine.qa.split_fidelity import compare_paint


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _review_fragment(original, fragment, images, parent_variant):
    """Measure the proposed sub-layout at the original parent's native density."""
    rebuilt = Image.new("RGBA", original.size)
    groups = {group.path: group for group in fragment.groups}
    sx, sy = original.width / fragment.canvas.width, original.height / fragment.canvas.height
    extends = []
    for layer, path in zip(fragment.layers, images, strict=True):
        if (
            layer.reference
            or not layer.visible
            or (layer.variant and layer.variant.type != "none" and layer.variant != parent_variant)
        ):
            continue
        opacity = layer.opacity
        chain = (layer.group or "").split("/")
        for depth in range(1, len(chain) + 1):
            group = groups.get("/".join(chain[:depth]))
            if group:
                opacity *= group.opacity if group.visible else 0
        if opacity == 0:
            continue
        with Image.open(path) as im:
            part = im.convert("RGBA")
        if opacity != 1:
            part.putalpha(part.getchannel("A").point(lambda a, weight=opacity: round(a * weight)))
        bounds = part.getchannel("A").getbbox()
        if not bounds:
            continue
        rect = layer.rect
        x, y = round(sx * rect.left), round(sy * rect.top)
        w, h = max(1, round(sx * rect.width)), max(1, round(sy * rect.height))
        l, t, r, b = bounds
        if (
            x + l * w / part.width < 0
            or y + t * h / part.height < 0
            or x + r * w / part.width > original.width
            or y + b * h / part.height > original.height
        ):
            extends.append(layer.id or layer.name)
        if part.size == (w, h):
            rebuilt.alpha_composite(part, (x, y))
        else:
            # Resize the intersecting area only. A child can intentionally overhang its parent.
            left, top = max(0, x), max(0, y)
            right, bottom = min(original.width, x + w), min(original.height, y + h)
            if right > left and bottom > top:
                box = (
                    (left - x) * part.width / w,
                    (top - y) * part.height / h,
                    (right - x) * part.width / w,
                    (bottom - y) * part.height / h,
                )
                part = part.resize((right - left, bottom - top), Image.Resampling.LANCZOS, box=box)
                rebuilt.alpha_composite(part, (left, top))
    score = compare_paint(original, rebuilt)
    return {
        "status": "review"
        if extends or max(score["max_rgb_error"], score["max_alpha_error"]) > 2
        else "pass",
        "method": "Visible child paint compared to parent at its native size on black and white. Alpha checked separately.",
        "max_level_error_allowed": 2,
        "visible_paint_outside_parent": extends,
        **score,
    }


def layer_packet(manifest_path: Path, layer_id: str) -> bytes:
    base = LayoutManifest.model_validate_json(manifest_path.read_bytes())
    parent = next((layer for layer in base.layers if layer.id == layer_id), None)
    if parent is None or parent.reference:
        raise ValueError("找不到可细拆的角色图层")
    source = (manifest_path.parent / parent.image.path).resolve()
    if not source.is_relative_to(manifest_path.parent.resolve()):
        raise ValueError("图层路径超出分层包")
    width, height = parent.image.width, parent.image.height
    size = {"width": width, "height": height}
    seed = {
        "format": base.format,
        "version": base.version,
        "name": parent.name,
        "canvas": size,
        "layers": [
            {
                "id": layer_id,
                "name": parent.name,
                "tags": parent.tags,
                "image": {"path": "parent.png", **size},
                "rect": {"left": 0, "top": 0, **size},
            }
        ],
    }
    brief = {
        "parent_layer_id": layer_id,
        "rect_in_character": parent.rect.model_dump(),
        "base_manifest_sha256": file_sha256(manifest_path),
        "source_parent_sha256": file_sha256(source),
        "task": "在父层原生像素画布上绘制子层与被遮挡的底色。按从后到前填写 fragment.json，"
        "每层给唯一 ID、角色语义、PNG 和局部 rect。校验中性合成，标出需要独立运动的部件。",
        "studio_submission": "用 refine 合并到新目录，再用 revise --layout 保存到同一个模型的新版本。",
        "swing_groups": {
            "SwingHair": "顶端固定的长发",
            "SwingLock": "短鬓发",
            "SwingFringe": "刘海发束",
            "SwingRear": "后颈发束",
            "SwingRibbon": "下垂飘带或流苏",
            "PinnedAccessory": "有固定扣点的饰品",
            "SewnDetail": "缝在衣料上的细节",
            "DrapedCord": "两端固定的横绳",
        },
        "merge_command": [
            "uv",
            "run",
            "kinurig",
            "refine",
            "layout_manifest.json",
            "fragment.json",
            "refined-layout",
            "--layer",
            layer_id,
        ],
    }
    profile = (parent.group or "").rsplit("/", 1)[-1]
    if profile in brief["swing_groups"]:
        seed["layers"][0]["group"] = profile
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.write(source, "parent.png")
        for name, content in [("fragment.json", seed), ("agent_brief.json", brief)]:
            archive.writestr(name, json.dumps(content, ensure_ascii=False, indent=2))
    return buffer.getvalue()


def refine_layer(base_path: Path, layer_id: str, fragment_path: Path, output: Path) -> Path:
    if output.exists():
        raise ValueError(f"输出目录已存在：{output}")
    base, errors = validate_layout_manifest_on_disk(base_path)
    if errors:
        raise ValueError("\n".join(errors))
    parent = next((layer for layer in base.layers if layer.id == layer_id), None)
    if parent is None or parent.reference:
        raise ValueError(f"找不到可替换的角色图层：{layer_id}")
    brief_path = fragment_path.with_name("agent_brief.json")
    if brief_path.is_file():
        brief = json.loads(brief_path.read_bytes())
        if (
            brief.get("parent_layer_id") != layer_id
            or brief.get("base_manifest_sha256") != file_sha256(base_path)
            or brief.get("source_parent_sha256")
            != file_sha256(base_path.parent / parent.image.path)
        ):
            raise ValueError("This packet belongs to different source art or a different layer")
    fragment = LayoutManifest.model_validate_json(fragment_path.read_bytes())
    local_fragment = fragment.model_copy(deep=True)
    rect = parent.rect
    sx, sy = rect.width / fragment.canvas.width, rect.height / fragment.canvas.height
    branch = "/".join(filter(None, (parent.group, "Refine_" + layer_id)))
    paths = {group.path for group in base.groups} | {layer.group or "" for layer in base.layers}
    if any(path == branch or path.startswith(branch + "/") for path in paths):
        raise ValueError(f"细拆分组与已有分组重名：{branch}")
    base.groups.append(LayoutGroup(path=branch, visible=parent.visible, opacity=parent.opacity))
    for group in fragment.groups:
        group.path = f"{branch}/{group.path}"
        base.groups.append(group)
    for layer in fragment.layers:
        r = layer.rect
        layer.rect = LayoutRect(
            left=rect.left + sx * r.left,
            top=rect.top + sy * r.top,
            width=sx * r.width,
            height=sy * r.height,
        )
        layer.group = f"{branch}/{layer.group}" if layer.group else branch
        if parent.variant and parent.variant.type != "none":
            if layer.variant and layer.variant.type != "none" and layer.variant != parent.variant:
                raise ValueError("父层和子层带有不同的可见性开关，请明确变体后再合并")
            layer.variant = parent.variant
    index = base.layers.index(parent)
    sources = (
        [(layer, base_path.parent) for layer in base.layers[:index]]
        + [(layer, fragment_path.parent) for layer in fragment.layers]
        + [(layer, base_path.parent) for layer in base.layers[index + 1 :]]
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "revision"
        (stage / "parts").mkdir(parents=True)
        for i, (layer, folder) in enumerate(sources):
            source = (folder / layer.image.path).resolve()
            if not source.is_relative_to(folder.resolve()):
                raise ValueError(f"图层路径超出分层包：{layer.name}")
            with Image.open(source) as image:
                if image.format != "PNG" or image.size != (layer.image.width, layer.image.height):
                    raise ValueError(f"PNG 格式或像素尺寸与清单不符：{layer.name}")
                image.verify()
            layer.image.path = f"parts/{i:04}.png"
            copyfile(source, stage / layer.image.path)
        base.layers = [layer for layer, _ in sources]
        manifest = write_layout_manifest(base, stage / "layout_manifest.json")
        _, errors = validate_layout_manifest_on_disk(manifest)
        if errors:
            raise ValueError("\n".join(errors))
        with Image.open(base_path.parent / parent.image.path) as im:
            score = _review_fragment(
                im.convert("RGBA"),
                local_fragment,
                [stage / layer.image.path for layer in fragment.layers],
                parent.variant,
            )
        (stage / "refinement-qa.json").write_text(
            json.dumps(
                {
                    "parent": layer_id,
                    "base_manifest_sha256": file_sha256(base_path),
                    "source_parent_sha256": file_sha256(base_path.parent / parent.image.path),
                    **score,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
        stage.rename(output)
    return output / "layout_manifest.json"
