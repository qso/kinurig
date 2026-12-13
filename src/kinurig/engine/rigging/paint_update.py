"""Repaint registered layers of an existing editable PSD2Live v2 project.

Run with python -m kinurig.engine.rigging.paint_update SOURCE.psd2live CHANGES.json DEST.psd2live.
CHANGES maps layer IDs to same-size PNGs (paths relative to the JSON). A wholly transparent
PNG retires that drawable at zero native opacity. Registered editor source data supplies the
placement; a caller cannot inadvertently move an item by providing a cropped paint file.
"""

import argparse
import asyncio
import base64
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from PIL import Image

from ..config import load_config
from .part_controls import _base_meshes
from .psd2live_cli import Psd2LiveCli
from .psd2live_mcp import Psd2LiveMcpSession
from .sleeve_clasps import bind_drape_swings


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def _digest(value):
    return hashlib.sha256(value if isinstance(value, bytes) else value.encode()).hexdigest()


def _index(archive):
    head = json.loads(archive.read("history/HEAD.json"))
    path = "history/nodes/" + _digest(head["headNodeId"]) + ".json"
    node = json.loads(archive.read(path))
    path = "history/revisions/" + _digest(node["revisionId"]) + ".json"
    return head, node, json.loads(archive.read(path)), path


def _source(archive):
    index = _index(archive)[2]
    ref = index["nodes"]["source"]
    return json.loads(archive.read(f"document/nodes/source/{ref}.json"))["value"]


def _write_archive(output, entries, manifest, changes):
    checksums = {}
    with zipfile.ZipFile(output, "w") as target:
        for key in sorted(entries.keys() | changes.keys()):
            if key in changes:
                data = changes[key]
                target.writestr(key, data, compress_type=zipfile.ZIP_DEFLATED)
            else:
                archive = entries[key]
                data = archive.read(key)
                target.writestr(archive.getinfo(key), data)
            checksums[key] = _digest(data)
        target.writestr(
            "manifest.json",
            _json(dict(manifest, files=checksums)),
            compress_type=zipfile.ZIP_DEFLATED,
        )


def _preserve_authoring(project, painted, staged):
    """Retain saved generator inputs, authored modifiers and artist Layout registration.

    A 3.9.1 texture edit to an explicitly generated Layout can silently switch a project from
    its original generator to generation-source and retire existing modifier contributions.
    Only the private staged file uses the existing HEAD slot. A fresh native checkpoint signs
    the result; this intermediate state is never published as project history.
    """
    with zipfile.ZipFile(project) as original, zipfile.ZipFile(painted) as current:
        manifest = json.loads(current.read("manifest.json"))
        if (
            manifest["version"] != 2
            or manifest["projectId"] != json.loads(original.read("manifest.json"))["projectId"]
        ):
            raise ValueError("修图需要同一 PSD2Live v2 工程的原始修订")
        before = _index(original)[2]["nodes"]
        _, _, index, revision_path = _index(current)
        for section in ("generation-source", "mesh-source", "rig", "layout"):
            if section in before:
                index["nodes"][section] = before[section]
            else:
                index["nodes"].pop(section, None)
        entries = {key: current for key in manifest["files"]}
        _write_archive(staged, entries, manifest, {revision_path: _json(index)})


def _commit_checkpoint(original, signed, result):
    """Append the editor's signed revision directly to the previously accepted history."""
    with zipfile.ZipFile(original) as old, zipfile.ZipFile(signed) as new:
        head, previous, _, _ = _index(old)
        _, node, _, revision_path = _index(new)
        if node["id"] in head["nodeOrder"]:
            raise ValueError("编辑器没有建立新的绘画修订")
        node.update(
            parentId=previous["id"], summary="Update registered artwork and retain authored rig"
        )
        head["headNodeId"] = node["id"]
        head["nodeOrder"].append(node["id"])
        manifest = json.loads(new.read("manifest.json"))
        entries = {key: new for key in manifest["files"] if not key.startswith("history/")}
        entries.update({key: old for key in old.namelist() if key.startswith("history/")})
        changes = {
            "history/HEAD.json": _json(head),
            "history/nodes/" + _digest(node["id"]) + ".json": _json(node),
            revision_path: new.read(revision_path),
        }
        _write_archive(result, entries, manifest, changes)
        return node["revisionId"]


def _registered(changes, source):
    rows = {row["id"]: row for row in source["layers"]}
    plan = {}
    for layer, path in changes.items():
        row = rows.get(layer)
        if not row or row.get("kind") != "Raster":
            raise ValueError(f"工程没有可换画的注册图层 {layer}")
        with Image.open(path) as image:
            if image.format != "PNG" or image.size != (row["rasterWidth"], row["rasterHeight"]):
                raise ValueError(
                    f"{layer} 需要同原注册尺寸的 PNG（{row['rasterWidth']} × {row['rasterHeight']}）"
                )
            rgba = image.convert("RGBA")
            plan[layer] = {
                "path": Path(path),
                "rgba_sha256": _digest(rgba.tobytes()),
                "retired": rgba.getchannel("A").getbbox() is None,
                "row": row,
            }
    if not plan:
        raise ValueError("没有指定待换图层")
    return plan


async def _apply_paint(session, source, plan, directory):
    await session.write("project", {"path": str(source)}, op="open")
    meshes = await _base_meshes(session)
    retires, edits = [], []
    for layer, item in plan.items():
        mesh = meshes.get(layer)
        if mesh is None:
            raise ValueError(f"注册图层 {layer} 缺少原生网格")
        item["mesh"] = mesh["target"].removeprefix("mesh:")
        if item["retired"]:
            retires.append({"kind": "mesh", "action": "static", "id": item["mesh"], "opacity": 0})
        elif item["rgba_sha256"] != item["row"].get("rgbaBlob"):
            edits.append(
                {
                    "operation": "layer_replace_image",
                    "request": {
                        "layer_id": layer,
                        "png_base64": base64.b64encode(item["path"].read_bytes()).decode(),
                        "rebuild_mesh": False,
                    },
                }
            )
    if retires:
        # An eye overlay, tongue or bang shadow can generate further drawables
        # from the same source. Hiding its base alone leaves those copies visible.
        owners = {p["mesh"]: layer for layer, p in plan.items() if p["retired"]}
        offset = 0
        while True:
            page, _ = await session.call(
                "workspace_inspect", {"scope": "objects", "offset": offset}
            )
            for obj in page["items"]:
                target = obj["target"]
                if not target.startswith("mesh:"):
                    continue
                drawable = target.removeprefix("mesh:")
                if drawable in owners:
                    continue
                suffix = drawable.split(":")[-1]
                try:
                    generated = bytes.fromhex(suffix).decode() if ":" in drawable else ""
                except (UnicodeError, ValueError):
                    generated = ""
                for mesh, layer in owners.items():
                    if (
                        obj.get("layerId") == layer
                        or drawable == mesh + "_SeeThrough"
                        or generated.endswith(":" + mesh)
                    ):
                        raise ValueError(
                            f"{layer} 还有生成网格 {drawable}，需从修订 Layout 重新绑定"
                        )
            offset += len(page["items"])
            if offset >= page["total"] or not page["items"]:
                break
        await session.write("workspace_call", {"edits": retires}, operation="rig_edit_structure")
    if edits:
        for start in range(0, len(edits), 128):
            await session.write(
                "workspace_apply_edits",
                {
                    "edits": edits[start : start + 128],
                    "summary": "Update registered paint",
                },
            )
    candidate = directory / "painted.psd2live"
    await session.write("project", {"path": str(candidate)}, op="save_as")
    return candidate


async def _sign(session, candidate, plan, controls, destination):
    await session.write("project", {"path": str(candidate)}, op="open")
    if controls:
        # The artist may have changed a hanging fabric's alpha contour while keeping its rect.
        # Register the private cloth cage against the surviving mesh so the shoulder pin stays put.
        changed_layers = [
            {"id": layer, "group": item["row"].get("groupPath")}
            for layer, item in plan.items()
            if not item["retired"]
        ]
        await bind_drape_swings(
            session, changed_layers, controls, await _base_meshes(session), replace=True
        )
    stack = (await session.call("modifier", {}, op="stack"))[0]
    rebake = []
    for entry in stack.get("entries", []):
        config = entry.get("config", {})
        if (
            entry.get("type") == "simulation"
            and entry.get("enabled")
            # Texture changes invalidate baked outputs, including untouched
            # garments. Current editor builds store bake metadata on the entry.
            and (config.get("auto_bake") or entry.get("bake") or config.get("bake"))
            and not entry.get("effective_enabled")
        ):
            rebake.append(config["id"])
            await session.write("simulation", {"id": config["id"]}, op="bake")
    if rebake:
        updated, _ = await session.call("modifier", {}, op="stack")
        active = {
            e["config"]["id"]
            for e in updated["entries"]
            if e["type"] == "simulation" and e["effective_enabled"]
        }
        if missing := set(rebake) - active:
            raise ValueError("换图后物理未恢复 " + ", ".join(sorted(missing)))
    checkpoint = await session.write(
        "history", {"summary": "Verify registered paint revision"}, op="checkpoint"
    )
    await session.write("project", {"path": str(destination)}, op="save_as")
    return checkpoint["revision"]


def _verify_source(project, plan, original=None):
    with zipfile.ZipFile(project) as archive:
        updated = _source(archive)
        rows = {row["id"]: row for row in updated["layers"]}
        if original:
            if [r["id"] for r in updated["layers"]] != [r["id"] for r in original["layers"]]:
                raise ValueError("未指定图层数量、顺序或注册发生变化")
            for row in original["layers"]:
                if row["id"] not in plan and row != rows[row["id"]]:
                    raise ValueError(f"未指定重绘的注册图层发生变化 {row['id']}")
        for layer, item in plan.items():
            row = rows[layer]
            if {k: v for k, v in row.items() if k != "rgbaBlob"} != {
                k: v for k, v in item["row"].items() if k != "rgbaBlob"
            }:
                raise ValueError(f"{layer} 的原生注册或元数据发生变化")
            expected = item["row"]["rgbaBlob"] if item["retired"] else item["rgba_sha256"]
            if row["rgbaBlob"] != expected:
                raise ValueError(f"{layer} 的原生 RGBA 和指定材料不匹配")


def _cubism_geometry(web, before, after, options, staging):
    from ..cubism_view.runtime import prepare_runtime
    from ..qa.review import _renderer

    if not (web / "wallpaper_config.json").exists():
        (web / "wallpaper_config.json").write_bytes(_json({"modelPath": "character.p2lrt"}))
    sdk = staging / "sdk"
    prepare_runtime(sdk)
    script = (Path(__file__).resolve().parents[1] / "qa" / "repaint_cubism.js").read_text()
    with _renderer(web) as (page, _):
        page.route("**/before.moc3", lambda route: route.fulfill(path=before))
        page.route("**/after.moc3", lambda route: route.fulfill(path=after))
        page.add_script_tag(path=str(sdk / "core.js"))
        page.wait_for_function("window.Live2DCubismCore?.Version?.csmGetVersion() > 0")
        page.add_script_tag(path=str(sdk / "framework.js"))
        return page.evaluate(
            script,
            {
                "retired": options["retired"],
                "edited": options["edited"],
                "tolerance": options["vertexTolerancePx"],
            },
        )


async def update_paint(source, changes, destination, *, controls=(), config=None):
    """Publish a separate editable project only after native reopen and external export checks."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or destination.exists():
        raise ValueError("请选择新的输出路径以保留已审定的工程")
    with zipfile.ZipFile(source) as archive:
        art = _source(archive)
    plan = _registered(changes, art)
    destination.parent.mkdir(parents=True, exist_ok=True)
    cfg = config or load_config().rigging
    cli = Psd2LiveCli(cfg)
    with tempfile.TemporaryDirectory(prefix=".paint-", dir=destination.parent) as folder:
        directory = Path(folder)
        async with Psd2LiveMcpSession(cfg, directory / "paint-workspace") as session:
            painted = await _apply_paint(session, source, plan, directory)
        staging, signed = directory / "authored.psd2live", directory / "native.psd2live"
        _preserve_authoring(source, painted, staging)
        async with Psd2LiveMcpSession(cfg, directory / "checkpoint-workspace") as session:
            revision = await _sign(session, staging, plan, controls, signed)
        ready = directory / "verified.psd2live"
        if _commit_checkpoint(source, signed, ready) != revision:
            raise ValueError("原生修订签名不一致")
        _verify_source(ready, plan, art)
        before, after = directory / "before", directory / "after"
        for project, target in ((source, before), (ready, after)):
            target.mkdir()
            await asyncio.to_thread(cli.export_target, project, "web", target)
        opts = {
            "edited": [p["mesh"] for p in plan.values() if not p["retired"]],
            "retired": [p["mesh"] for p in plan.values() if p["retired"]],
            # Repacking/resampling an authored key can change subpixel positions on a large canvas.
            # Keep a firm real-pixel limit, alongside identical topology, parameters and opacity.
            "vertexTolerancePx": max(0.1, 0.0015 * max(art["canvasWidth"], art["canvasHeight"])),
        }
        options = directory / "mesh-ids.json"
        options.write_bytes(_json(opts))
        check = await asyncio.to_thread(
            subprocess.run,
            [
                shutil.which("node") or "node",
                str(Path(__file__).resolve().parents[1] / "qa" / "repaint_geometry.cjs"),
                str(before),
                str(after),
                str(options),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if check.returncode not in (0, 1) or not check.stdout.strip():
            raise RuntimeError(f"无法验证原生重绘 {check.stderr[-800:]}")
        geometry = json.loads(check.stdout)
        if not geometry["pass"]:
            raise ValueError(
                f"重绘改变已绑定几何，请从修订后的 Layout 重新绑定。{geometry['checks']}"
            )
        native_before, native_after = directory / "before-vts", directory / "after-vts"
        for project, target in ((source, native_before), (ready, native_after)):
            target.mkdir()
            await asyncio.to_thread(cli.export_target, project, "vtube-studio", target)
        cubism = await asyncio.to_thread(
            _cubism_geometry,
            after,
            native_before / "character.moc3",
            native_after / "character.moc3",
            opts,
            directory,
        )
        if not cubism["pass"]:
            raise ValueError("Cubism 重导出的参数、网格或姿态超出容差，请从修订 Layout 重新绑定")
        if destination.exists():
            raise FileExistsError(destination)
        with ready.open("rb") as artifact:
            project_digest = hashlib.file_digest(artifact, "sha256").hexdigest()
        # Publish with exclusive creation, so two concurrent calls cannot replace one another.
        os.link(ready, destination)
        retired = {layer for layer, item in plan.items() if item["retired"]}
        return {
            "revision": revision,
            "project_sha256": project_digest,
            "layers": {
                name: {k: item[k] for k in ("rgba_sha256", "retired", "mesh")}
                for name, item in plan.items()
            },
            "visible_controls": [c for c in controls if c["layer"] not in retired],
            "geometry": geometry,
            "cubism": cubism,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("changes", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--controls", type=Path, help="Studio part-controls.json or wallpaper_config.json"
    )
    args = parser.parse_args()
    mapping = {
        k: args.changes.parent / value for k, value in json.loads(args.changes.read_text()).items()
    }
    controls = json.loads(args.controls.read_text()) if args.controls else []
    if isinstance(controls, dict):
        controls = controls["partControls"]
    report = asyncio.run(update_paint(args.source, mapping, args.destination, controls=controls))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
