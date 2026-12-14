"""Propose the moving pieces before drawing a single triangle.

Automatic cuts require a continuous trace and a reversible join. A branch
in the silhouette proves multiple free ends, not which paint lies behind
them. Ask for an ownership drawing in that case and keep the art intact.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

from PIL import Image

from ..models.schemas import LayoutManifest
from ..packaging.layout_manifest import validate_layout_manifest_on_disk, write_layout_manifest
from ..rigging.material_motion import read_materials
from ..rigging.sleeve_clasps import is_shoulder_drape
from .articulation import articulate
from .motion_plan import read_alpha, terminal_fan
from .strip_sections import measure_strips, section_strips


def _document(manifest):
    layout, errors = validate_layout_manifest_on_disk(manifest)
    if errors:
        raise ValueError("\n".join(errors))
    data = layout.model_dump(mode="json", exclude_none=True)
    layers = [r for r in data["layers"] if not r.get("reference")]
    if any(not row.get("id") for row in layers):
        raise ValueError("运动规划需要稳定的绘层 ID")
    return data, layers


def _signature(data, folder):
    """Ignore filename normalisation during protected import; verify decoded ink instead."""
    digest = hashlib.sha256()
    for layer in data["layers"]:
        with Image.open(folder / layer["image"]["path"]) as im:
            digest.update(im.convert("RGBA").tobytes())
    signature = {
        **data,
        "layers": [
            {**r, "image": {k: v for k, v in r["image"].items() if k != "path"}}
            for r in data["layers"]
        ],
    }
    digest.update(json.dumps(signature, sort_keys=True, separators=(",", ":")).encode())
    for name in ("motion-materials.json", "pose-packs.json", "backing-plates.json"):
        file = folder / name
        if file.is_file():
            digest.update(name.encode())
            digest.update(json.dumps(json.loads(file.read_bytes()), sort_keys=True).encode())
    return digest.hexdigest()


def plan_motion(manifest: Path):
    """The plan is a reviewable recipe, never permission to erase original paint."""
    data, rows = _document(manifest)
    folder = manifest.parent
    materials = read_materials(rows, folder)
    existing = folder / "motion-surfaces.json"
    if existing.exists():
        raise ValueError("分件已有运动记录，请从对应的原始布局重新规划")
    canvas = data["canvas"]
    movable = measure_strips(rows, folder, materials, canvas)
    notes = []
    strips = []
    top = []
    panels = []
    limbs = []
    for layer in rows:
        key = layer["id"]
        tags = set(layer["tags"])
        group = (layer.get("group") or "").split("/")
        rect = layer["rect"]
        if layer.get("variant") or layer.get("opacity", 1) != 1 or not layer.get("visible", True):
            continue
        if "arm" in tags and not tags.intersection({"accessory", "rigid"}):
            limbs.append(key)
            if "sleeve" in tags or materials.get(key) not in ("skin", None):
                notes.append(
                    {"layer": key, "reason": "袖布与手臂需分别标明材质，再检查肘、腕两处连接"}
                )
        if "top" in tags and not tags.intersection({"accessory", "rigid"}):
            if "FittedPanel" in group:
                panels.append(key)
            elif rect["height"] >= 0.1 * canvas["height"]:
                top.append(key)
        if "ribbon" in tags and is_shoulder_drape(layer):
            notes.append({"layer": key, "reason": "保留肩部挂点与连续披帛，复核抬臂时的下摆"})
            continue
        if "ribbon" in tags and key in movable:
            guide = movable[key]
            if guide["arc_px"] >= guide["width_px"] * 8:
                strips.append(key)
                continue
        if rect["height"] < 0.115 * canvas["height"] or not tags.intersection(
            {"skirt", "bottom", "hair", "ribbon"}
        ):
            continue
        fan = terminal_fan(read_alpha(layer, folder))
        if fan and fan["confidence"] == "stable":
            branches = [r for r in fan["ends"] if r["tip"][1] - fan["junction"] > 0.13]
            if len(branches) >= 2:
                notes.append(
                    {
                        "layer": key,
                        "reason": "复核分叉各自的挂点、遮挡次序与补画",
                        "branches": branches,
                        "junction": fan["junction"],
                    }
                )
                continue
        if "ribbon" in tags:
            notes.append({"layer": key, "reason": "未找到连续单一长带的路径，保留原布料绑定"})
        if (
            {"back", "hair"} <= tags
            and rect["height"] > 0.27 * canvas["height"]
            and rect["width"] > 0.2 * canvas["width"]
        ):
            notes.append({"layer": key, "reason": "宽发帘需要发缕方向和遮挡底画"})
    table = {r["id"]: r for r in rows}
    if {"left", "right"} - {s for k in panels for s in table[k]["tags"]}:
        panels = []
        for key in top:
            notes.append(
                {
                    "layer": key,
                    "reason": "核对胸衣上下缝线与附件，用整幅画布归一化坐标标出 upper、lower 后再切",
                }
            )
    protected = (folder / "pose-packs.json").is_file() or any(
        r.get("variant") and "arm" in r.get("tags", []) for r in rows
    )
    if protected and limbs:
        notes.append({"layers": limbs, "reason": "手势含替换层，先核对每个动作的关节与遮挡关系"})
    return {
        "format": "motion-preflight",
        "version": 1,
        "input_sha256": _signature(data, folder),
        "articulation": {"arms": "keep" if protected else "auto"},
        "existing_panels": panels,
        "strips": strips,
        "review": notes,
    }


def prepare_motion(manifest: Path, recipe=None):
    """Run only in a private staging folder. Keep prior evidence scoped to its original ink."""
    from ..pipeline import write_json

    folder = manifest.parent
    data, rows = _document(manifest)
    if (folder / "motion-surfaces.json").exists():
        raise ValueError("不能对已经分段的布局重复切片")
    sheet = recipe or plan_motion(manifest)
    if (sheet.get("format"), sheet.get("version")) != ("motion-preflight", 1) or sheet.get(
        "input_sha256"
    ) != _signature(data, folder):
        raise ValueError("运动方案与原画、层序或材质不一致")
    if (folder / "backing-plates.json").is_file():
        from .occlusion import verify_backings

        verify_backings(manifest)
    stack = rows[::-1]
    materials = read_materials(rows, folder)
    labels = {}
    by_id = {r["id"]: r for r in stack}
    art = sheet["articulation"]
    fitted = sheet.get("existing_panels", [])
    if art.get("bodice"):
        if fitted:
            raise ValueError("已分层的胸衣与整片上装切缝不能重复绑定")
        materials.setdefault(art["bodice"]["layer"], "fitted")
    if fitted and not {"left", "right"} <= {
        t for k in fitted for t in by_id.get(k, {}).get("tags", [])
    }:
        raise ValueError("贴身衣片需要核对左右两边")
    for key in fitted:
        layer = by_id.get(key)
        if (
            not layer
            or "top" not in layer["tags"]
            or not (layer.get("group") or "").endswith("/FittedPanel")
            or layer.get("variant")
            or not layer.get("visible", True)
            or layer.get("opacity", 1) != 1
        ):
            raise ValueError(f"缺少已配对的贴身衣片 {key}")
        layer["group"] = "Body/Bust/FittedPanel"
    entries = []
    for key in sheet["strips"]:
        layer = by_id.get(key)
        if not layer or "ribbon" not in layer["tags"] or materials.get(key, "fabric") != "fabric":
            raise ValueError(f"{key} 没有可独立运动的飘带绘面")
        materials[key] = "fabric"
        labels[key] = layer["name"]
        entries.append({"id": key, "role": "ribbon"})
    anatomy = articulate(art, stack, folder, materials, labels, data["canvas"])
    strips = section_strips(entries, stack, folder, materials, labels, data["canvas"])
    if strips.keys() != set(sheet["strips"]):
        raise ValueError("长带切点需要复核，存在断线或粘连部件")
    report = {
        "format": "motion-surfaces",
        "version": 1,
        "plan": sheet,
        "layers": {},
        "labels": labels,
        "strips": strips,
        "articulation": anatomy,
    }
    # Evidence for an old registration must never be mistaken for acceptance
    # of new pixels. Archive it with its previous fingerprint in this recipe.
    for name in ("backing-plates", "split-fidelity", "part-plan", "refinement-qa"):
        file = folder / (name + ".json")
        if file.exists():
            report.setdefault("prior_evidence", {})[name] = json.loads(file.read_bytes())
            file.unlink()
    data["layers"] = [r for r in data["layers"] if r.get("reference")] + stack[::-1]
    write_layout_manifest(LayoutManifest.model_validate(data), manifest)
    write_json(folder / "motion-materials.json", materials)
    write_json(folder / "motion-surfaces.json", report)
    return report


def apply_motion(manifest: Path, out: Path, recipe: Path | None = None):
    from ..pipeline import import_layout

    if out.exists():
        raise FileExistsError(out)
    sheet = json.loads(recipe.read_bytes()) if recipe else plan_motion(manifest)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        draft = Path(td) / "layout"
        current = import_layout(manifest, draft)
        prepare_motion(current, sheet)
        _document(current)
        draft.rename(out)
    return out / "layout_manifest.json"
