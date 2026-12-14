"""Link registered source drawings to real editor controls and exported triangles."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from ..cubism_view.importer import _asset, _find_settings
from ..rigging.part_controls import _base_meshes
from ..rigging.psd2live_mcp import Psd2LiveMcpSession


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


async def _inspect(config, project):
    """Open a disposable session. Do not regenerate, save, or infer IDs from filenames."""
    result = {}
    with TemporaryDirectory(prefix="edit-map-") as tmp:
        async with Psd2LiveMcpSession(config.rigging, Path(tmp) / "store") as session:
            await session.write("project", {"path": str(project.resolve())}, op="open")
            for key, row in (await _base_meshes(session)).items():
                target = row["target"]
                info, _ = await session.call("workspace_inspect", {"target": target})
                result[key] = {
                    "mesh": target.removeprefix("mesh:"),
                    "axes": list(info.get("axes", {})),
                    "parents": [
                        {k: p[k] for k in ("target", "name", "parameters") if k in p}
                        for p in info.get("inherited", [])
                    ],
                }
    return result


def _dimensions(folder, names):
    result = []
    for name in names:
        with Image.open(_asset(folder, name, ".png")) as image:
            result.append(image.size)
    return result


def _cell(value):
    # Spreadsheet applications can evaluate untrusted layer names as formulas.
    if isinstance(value, str):
        value = " ".join(value.splitlines()).strip()
        if value.lstrip("\ufeff \t").startswith(("=", "+", "-", "@")):
            return "'" + value
    return value


def _table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "分组",
                "部件",
                "图层 ID",
                "绘图文件",
                "ArtMesh",
                "单独控制",
                "直接参数",
                "父级变形器",
                "继承参数",
                "物理输出",
                "边界点",
                "内部点",
                "边距中位数 px",
                "三角形",
                "九姿态最大翻面数",
                "原始宽 px",
                "分层宽 px",
                "交付密度",
                "预览密度",
                "检查提示",
            ]
        )
        for item in rows:
            mesh = item.get("topology", {})
            line = [
                item.get("group"),
                item["name"],
                item["layer"],
                item["image"],
                item.get("mesh"),
                item.get("manual"),
                " ".join(item.get("axes", [])),
                " / ".join(p.get("name") or p["target"] for p in item.get("parents", [])),
                " ".join(item.get("inherited", [])),
                " ".join(item.get("physics", [])),
                mesh.get("boundary"),
                mesh.get("interior"),
                mesh.get("edge_median_px"),
                mesh.get("triangles"),
                mesh.get("flipped_max") if mesh.get("pose_samples") else None,
                item.get("original_width"),
                item.get("layer_width"),
                item.get("delivered_density"),
                item.get("preview_density"),
                " / ".join(item["review"]),
            ]
            writer.writerow([_cell(v) for v in line])


def export_map(manifest, native, package, survey, config, controls, *, output=None):
    """Report actual UV sampling per layout px. Texture size does not imply detail."""
    output = native.parent if output is None else Path(output)
    source = manifest.parent
    project = source / "character.psd2live"
    if not project.is_file() or not survey.get("meshes"):
        return {"status": "not_applicable"}
    model = _find_settings(package.resolve())
    references = json.loads(model.read_text(encoding="utf-8-sig"))["FileReferences"]
    moc = _asset(model.parent, references["Moc"], ".moc3")
    if survey["moc_sha256"] != _digest(moc):
        raise ValueError("交付与网格取样使用了不同的 MOC")
    settings = json.loads((native / "cubism-view.json").read_bytes())
    sheets = _dimensions(model.parent, references["Textures"])
    preview = _dimensions(native.resolve(), settings["textures"])
    simulated = set()
    if references.get("Physics"):
        p = _asset(model.parent, references["Physics"], ".physics3.json")
        if survey.get("physics_sha256") != _digest(p):
            raise ValueError("交付与网格取样使用了不同的物理文件")
        physics = json.loads(p.read_text(encoding="utf-8-sig"))
        simulated = {
            o["Destination"]["Id"] for g in physics["PhysicsSettings"] for o in g["Output"]
        }
    path = output / "edit-map.json"
    project_hash = _digest(project)
    # Read the active revision instead of trusting a previous export's IDs.
    mapping = asyncio.run(_inspect(config, project))
    meshes = {m["mesh"]: m for m in survey["meshes"]}
    names = set(survey["parameters"])
    manual = {c["layer"]: c for c in controls}
    detail = source / "portrait-detail.json"
    sr = json.loads(detail.read_bytes()).get("layers", {}) if detail.is_file() else {}
    rows = []
    for layer in json.loads(manifest.read_bytes())["layers"]:
        if layer.get("reference"):
            continue
        key = layer.get("id")
        control = manual.get(key, {})
        item = {
            "layer": key,
            "name": control.get("label") or layer.get("name") or key,
            "group": layer.get("group"),
            "image": layer["image"]["path"],
            "layer_width": layer["image"].get("width"),
            "review": [],
        }
        rows.append(item)
        meta = sr.get(key, {})
        if meta.get("before"):
            item["original_width"] = meta["before"][0]
        if key not in mapping:
            item["review"].append("源工程未匹配")
            continue
        item.update(mapping[key])
        mesh = meshes.get(item["mesh"])
        if mesh is None:
            item["review"].append("导出未匹配")
            continue
        item["topology"] = mesh
        if control.get("mesh") == item["mesh"] and control.get("parameter") in names:
            item["manual"] = control["parameter"]
        item["inherited"] = list(
            dict.fromkeys(p for parent in item["parents"] for p in parent.get("parameters", []))
        )
        item["physics"] = sorted(simulated.intersection(item["axes"] + item["inherited"]))
        sheet, density = mesh["sheet"], mesh["uv_area_per_px2"]
        if density and 0 <= sheet < min(len(sheets), len(preview)):
            for name, dims in (("delivered", sheets), ("preview", preview)):
                item[name + "_density"] = round(math.sqrt(density * math.prod(dims[sheet])), 3)
            if item["preview_density"] < item["delivered_density"] * 0.8:
                item["review"].append("预览贴图已缩小")
        if mesh["flipped_max"]:
            item["review"].append("检查侧转翻面")
        if (
            mesh["boundary"] >= 160
            and mesh["boundary"] > 3 * mesh["interior"]
            and (mesh["edge_median_px"] or 0) < 3
        ):
            item["review"].append("边界过密候选")
    matched = sum("topology" in row for row in rows)
    summary = {
        "status": "measured" if matched == len(rows) else "partial",
        "layers": len(rows),
        "matched": matched,
        "review": sum(bool(r["review"]) for r in rows),
    }
    record = {
        **summary,
        "version": 1,
        "project_sha256": project_hash,
        "moc_sha256": survey["moc_sha256"],
        "physics_sha256": survey.get("physics_sha256"),
        "poses": survey["poses"],
        "density_unit": "sqrt(uv_texel_area / neutral_layout_area_px2)",
        "items": rows,
    }
    _table(output / "edit-map.csv", rows)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    return summary


def collect_map(manifest, native, package, survey, config, controls, *, output=None):
    """Keep the native inspection available when an old source is missing."""
    try:
        return export_map(manifest, native, package, survey, config, controls, output=output)
    except (OSError, RuntimeError, ValueError, KeyError, TimeoutError) as error:
        return {"status": "not_measured", "reason": type(error).__name__}
