"""Versioned, registered secondary drawings for independently moving materials."""

import hashlib
import json
import tempfile
from pathlib import Path

from PIL import Image

from .pass_cache import locked_artwork


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def separate_materials(provider, inputs: list[Path], parts: list[str], dest: Path):
    """Request full-size plates without any other body parts as donor paint.

    Inputs are ordered from back to front. Descriptions belong to the
    character's cut sheet. Never accept a stale result after a change in
    plate ownership, source, ordering or prompt.
    """
    if not inputs or not 2 <= len(parts) <= 5 or not all(s.strip() for s in parts):
        raise ValueError("需要底图与 2 至 5 张独立绘面说明")
    recipe = {
        "format": "material-separation",
        "version": 1,
        "sources": [_digest(p) for p in inputs],
        "layers": [
            "blank white background only. Every other layer isolated on transparency. "
            "Continue the same ink lines, gradients and folds behind the next piece. "
            "Do not repeat any visible line or feature on two layers",
            *parts,
        ],
    }
    dest.parent.mkdir(exist_ok=True, parents=True)
    async with locked_artwork(dest):
        if dest.exists():
            prior = json.loads((dest / "separation.json").read_bytes())
            if prior["recipe"] != recipe or prior["plates"] != [
                _digest(dest / f"layer{i}.png") for i in range(len(parts) + 1)
            ]:
                raise ValueError(f"{dest.name} 的分件定义或绘面有变化，请另建修订版")
            return dest
        with tempfile.TemporaryDirectory(dir=dest.parent) as td:
            root = Path(td) / "pass"
            root.mkdir()
            with Image.open(inputs[0]) as image:
                plate = image.convert("RGBA")
            for path in inputs[1:]:
                with Image.open(path) as image:
                    if image.size != plate.size:
                        raise ValueError("分层输入必须有相同的画布")
                    plate.alpha_composite(image.convert("RGBA"))
            white = Image.new("RGB", plate.size, "white")
            white.paste(plate, mask=plate.getchannel("A"))
            white.save(root / "input.png")
            results = await provider.decompose_layers(
                root / "input.png", recipe["layers"], root, "layer"
            )
            hashes = []
            for i in range(len(parts) + 1):
                file = root / f"layer{i}.png"
                with Image.open(file) as image:
                    if i and not image.convert("RGBA").getchannel("A").getbbox():
                        raise ValueError(f"{dest.name} 的分层 {i} 缺少图像")
                hashes.append(_digest(file))
            (root / "separation.json").write_text(
                json.dumps({"recipe": recipe, "plates": hashes}, ensure_ascii=False, indent=2)
            )
            (root / "usage.json").write_text(
                json.dumps([item.cost.model_dump() for item in results if item.cost])
            )
            root.rename(dest)
    return dest
