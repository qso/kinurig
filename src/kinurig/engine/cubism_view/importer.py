"""Import an authored Cubism package as a Studio reference without re-rigging it."""

import hashlib
import json
import math
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

from ..pipeline import TARGETS, job_lock, read_job, root_for, write_json
from .runtime import ASSETS, prepare_runtime

VIEW_FILES = ("index.html", "viewer.js", "viewer.css", "structure.js")


def stage_exported_view(cfg, root, temporary):
    """Build a local Studio view of the same MOC and actions exported for VTube Studio."""
    settings = _find_settings(root / TARGETS["vtube"])
    local = cfg.model_copy(deep=True)
    local.project.outputs_dir = str(temporary)
    imported = import_model(local, settings, root.name, texture_limit=2048)
    view = imported / TARGETS["web"]
    # Generated packages may include a large paint atlas and many nearly
    # empty full-size shadow sheets. Keep the most detailed sheet at source
    # resolution without allocating 4096² for every single shadow.
    catalog = view / "cubism-view.json"
    data = _read(catalog)
    textures = [
        _asset(settings.parent, path, ".png")
        for path in _read(settings)["FileReferences"]["Textures"]
    ]
    primary = max(range(len(textures)), key=lambda i: textures[i].stat().st_size)
    _texture(textures[primary], view / data["textures"][primary], 4096)
    data["primaryTexture"] = primary
    # Only our generated delivery uses the calibrated full-body response.
    # An imported commercial package retains its own motion mappings.
    report = root / "qa/layers.json"
    from ..qa.binding_review import plan

    features = _read(report).get("rig_features", {}) if report.is_file() else {}
    materials = features.get("material_motion", {})
    acting = features.get("acting", {})
    if acting.get("motions"):
        # The generated stock expressions all own the same facial controls.
        # Blush, eye decorations, and unrelated model toggles stay additive.
        moods = {"angry", "gloom", "sad", "shy", "sleepy", "smile", "surprised"}
        refs = _read(settings)["FileReferences"]
        labels = {
            row.get("Name")
            for row in refs.get("Expressions", [])
            if Path(row["File"]).name.removesuffix(".exp3.json").split(".")[-1] in moods
        }
        data["moods"] = [row["id"] for row in data["expressions"] if row["name"] in labels]
        # A modifier export may have an opaque, generated filename. Use its
        # declared motion group for a stable action label in the workbench.
        by_file = {
            Path(row["File"]).name.removesuffix(".motion3.json"): key
            for key, members in refs.get("Motions", {}).items()
            if key in acting["motions"] and len(members) == 1
            for row in members
        }
        for row in data["clips"]:
            if row["name"] in by_file:
                row["name"] = by_file[row["name"]]
        data["facialClips"] = [
            row["id"] for row in data["clips"] if row["name"] in acting["motions"]
        ]
    if binding := plan(features):
        data["bindingReview"] = binding
    if "ParamDrapeLift" in data.get("parameters", {}) or materials.get("pitch_layers"):
        data["coordinatedMotion"] = True
    if materials.get("articulated"):
        data["articulated"] = list(materials["articulated"])
        data["garmentShadows"] = {
            item["cast"]: {"caster": mesh, "receivers": item["receivers"]}
            for mesh, item in materials["articulated"].items()
            if item.get("cast") and item.get("receivers")
        }
    if materials.get("streamers"):
        data["streamers"] = [
            list(group)
            for group in dict.fromkeys(
                tuple(row["members"])
                for row in materials["streamers"].values()
                if row.get("members")
            )
        ]
    if materials.get("stance"):
        from ..rigging.stance_projection import bend_parameters

        data["stance"] = materials["stance"]
        data["bendCurve"] = [bend_parameters(data["stance"], i / 32) for i in range(33)]
    wallpaper = root / TARGETS["web"] / "wallpaper_config.json"
    if wallpaper.is_file():
        frame = _read(wallpaper).get("performanceFrame", {})
        if frame.get("neutral_bounds") and frame.get("bounds"):
            data["performanceFrame"] = frame
    write_json(catalog, data)
    return view


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _asset(folder, relative, suffix):
    if (
        not isinstance(relative, str)
        or any(
            not part or part.startswith(".") or ":" in part or "\\" in part
            for part in relative.split("/")
        )
        or not relative.lower().endswith(suffix)
    ):
        raise ValueError(f"模型引用了不受支持的资源 {relative!r}")
    path = (folder / relative).resolve()
    if not path.is_relative_to(folder):
        raise ValueError("模型引用超出资源目录")
    if not path.is_file():
        raise FileNotFoundError(relative)
    return path


def _find_settings(source):
    if source.is_file() and source.name.lower().endswith(".model3.json"):
        return source
    found = sorted(source.glob("*.model3.json"))
    if len(found) != 1:
        raise ValueError("请选择一份 .model3.json 或仅含一份模型说明的目录")
    return found[0]


def _texture(source, target, limit):
    with Image.open(source) as image:
        if image.format != "PNG":
            raise ValueError(f"贴图格式与扩展名不匹配 {source.name}")
        if max(image.size) <= limit:
            image.verify()
            shutil.copyfile(source, target)
        else:
            rgba = image.convert("RGBA")
            rgba.thumbnail((limit, limit), Image.Resampling.LANCZOS)
            rgba.save(target, compress_level=4)


def import_model(cfg, source, job_id, *, title=None, texture_limit=2048, sdk_zip=None, entry=None):
    source = Path(source).expanduser().resolve()
    if source.is_file() and source.suffix.lower() in {".rar", ".zip"}:
        from .archive import unpack_native

        with tempfile.TemporaryDirectory() as temporary:
            settings = unpack_native(source, Path(temporary), entry)
            return import_model(
                cfg, settings, job_id, title=title, texture_limit=texture_limit, sdk_zip=sdk_zip
            )
    settings = _find_settings(source)
    folder = settings.parent
    spec = _read(settings)
    refs = spec["FileReferences"]
    moc = _asset(folder, refs["Moc"], ".moc3")
    with moc.open("rb") as stream:
        if stream.read(4) != b"MOC3":
            raise ValueError("模型二进制缺少 MOC3 标记")
    if not refs.get("Textures") or texture_limit not in {1024, 2048, 4096, 8192}:
        raise ValueError("需要有效的模型贴图与 1024 / 2048 / 4096 / 8192 试玩贴图上限")
    root = root_for(cfg, job_id)
    root.parent.mkdir(exist_ok=True, parents=True)
    with job_lock(root), tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        project = Path(tmp) / root.name
        web = project / TARGETS["web"]
        data = web / "model"
        data.mkdir(parents=True)
        identity = hashlib.sha256()
        seen = set()

        def track(path):
            if path not in seen:
                seen.add(path)
                with path.open("rb") as file:
                    stamp = (
                        path.relative_to(folder).as_posix().encode()
                        + b"\0"
                        + hashlib.file_digest(file, "sha256").digest()
                    )
                identity.update(stamp)
                if path not in inferred_files:
                    declared_identity.update(stamp)
            return path

        declared_identity = hashlib.sha256()
        inferred_files = set()
        track(settings)
        tracking = {}
        for candidate in sorted(folder.glob("*.vtube.json")):
            value = _read(candidate)
            if value.get("FileReferences", {}).get("Model") == settings.name:
                track(candidate)
                tracking = value
                break
        textures = [_asset(folder, entry, ".png") for entry in refs["Textures"]]
        catalog = {"textures": [], "parameters": {}, "expressions": [], "clips": [], "issues": []}
        track(moc)
        for item in textures:
            track(item)
        for key, suffix in [
            ("Physics", ".physics3.json"),
            ("Pose", ".pose3.json"),
            ("DisplayInfo", ".cdi3.json"),
        ]:
            if refs.get(key):
                src = track(_asset(folder, refs[key], suffix))
                info = _read(src)
                if key == "DisplayInfo":
                    catalog["parts"] = {
                        part["Id"]: part.get("Name") or part["Id"] for part in info.get("Parts", [])
                    }
                    groups = {
                        x["Id"]: x.get("Name", x["Id"]) for x in info.get("ParameterGroups", [])
                    }
                    catalog["parameters"] = {
                        x["Id"]: {
                            "name": x.get("Name") or x["Id"],
                            "group": groups.get(x.get("GroupId"), "其他参数"),
                        }
                        for x in info.get("Parameters", [])
                    }
                else:
                    target = key.lower() + suffix
                    shutil.copyfile(src, data / target)
                    catalog[key.lower()] = "model/" + target
                    if key == "Physics":
                        catalog["physicsGroups"] = len(info.get("PhysicsSettings", []))

        hotkeys = tracking.get("Hotkeys", [])
        files = tracking.get("FileReferences", {})

        action_files = {}

        def variations(kind, suffix, declared):
            items = {}
            for file, name in declared:
                if file:
                    items.setdefault(file, name)
            # VTS often lists just the basename even if the file lives under
            # expressions/ or motions/. Only accept unambiguous matches in this model.
            children = {}
            for directory in folder.iterdir():
                if directory.name.lower() not in {
                    kind,
                    "motions" if kind == "clips" else "expressions",
                }:
                    continue
                if not directory.is_dir() or directory.is_symlink():
                    continue
                for child in sorted(directory.glob("*" + suffix)):
                    relative = child.relative_to(folder).as_posix()
                    children.setdefault(child.name, []).append(relative)
            for path in sorted(folder.glob("*" + suffix)):
                items.setdefault(path.name, "")
            aliases = {}
            for basename, paths in children.items():
                if len(paths) == 1 and not (folder / basename).exists():
                    aliases[basename] = paths[0]
                for relative in paths:
                    if basename not in items or aliases.get(basename) != relative:
                        items.setdefault(relative, "")
            seen_variants = {}
            for name, label in items.items():
                try:
                    path = _asset(folder, aliases.get(name, name), suffix)
                    if name in aliases or ("/" in name and not any(f == name for f, _ in declared)):
                        inferred_files.add(path)
                    track(path)
                except FileNotFoundError:
                    catalog["issues"].append(f"原包缺少 {name}")
                    continue
                if path in seen_variants:
                    action_files[name] = seen_variants[path]
                    if name == files.get("IdleAnimation"):
                        catalog["idle"] = seen_variants[path]
                    continue
                obj = _read(path)
                idx = str(len(catalog[kind]))
                item = {"id": kind + "-" + idx, "name": label or path.name[: -len(suffix)]}
                if kind == "expressions":
                    changes = obj.get("Parameters", [])
                    item["values"] = [
                        {"id": p["Id"], "value": p["Value"], "blend": p.get("Blend", "Add")}
                        for p in changes
                        if isinstance(p.get("Value"), (float, int))
                        and math.isfinite(p["Value"])
                        and isinstance(p.get("Id"), str)
                    ]
                    for attr in ("FadeInTime", "FadeOutTime"):
                        if isinstance(obj.get(attr), (int, float)) and math.isfinite(obj[attr]):
                            item[attr] = max(0, float(obj[attr]))
                else:
                    dest = "clip" + idx + suffix
                    shutil.copyfile(path, data / dest)
                    item.update(path="model/" + dest, seconds=obj["Meta"]["Duration"])
                    if name == files.get("IdleAnimation"):
                        catalog["idle"] = item["id"]
                seen_variants[path] = item["id"]
                action_files[name] = item["id"]
                catalog[kind].append(item)

        expressions = [(e.get("File"), e.get("Name")) for e in refs.get("Expressions", [])]
        motions = [(m.get("File"), "") for group in refs.get("Motions", {}).values() for m in group]
        for h in hotkeys:
            file = h.get("File", "")
            if file.endswith(".exp3.json"):
                expressions.append((file, h.get("Name")))
            elif file.endswith(".motion3.json"):
                motions.append((file, h.get("Name")))
        if files.get("IdleAnimation"):
            motions.insert(0, (files["IdleAnimation"], ""))
        variations("expressions", ".exp3.json", expressions)
        variations("clips", ".motion3.json", motions)
        if not catalog.get("idle"):
            # Prefer calm interactive follow clip ("studioFollow") so hair/cloth/bust settle
            # cleanly when the user stops moving the pointer (matching commercial Cubism rigs).
            follow = next(
                (action_files[name] for name in action_files if "studiofollow" in name.lower()),
                None,
            )
            if follow:
                catalog["idle"] = follow
            else:
                idle = next(
                    (
                        items
                        for name, items in refs.get("Motions", {}).items()
                        if name.lower() == "idle"
                    ),
                    [],
                )
                if idle:
                    catalog["idle"] = action_files.get(idle[0].get("File"))
        elif any("studiofollow" in name.lower() for name in action_files):
            follow = next(
                action_files[name] for name in action_files if "studiofollow" in name.lower()
            )
            catalog["idle"] = follow
        bindings = []
        for h in hotkeys:
            kind = {
                "ToggleExpression": "expression",
                "TriggerAnimation": "clip",
                "RemoveAllExpressions": "clear",
            }.get(h.get("Action"))
            target = action_files.get(h.get("File"))
            keys = [str(h.get("Triggers", {}).get(f"Trigger{i}") or "") for i in range(1, 4)]
            if kind and h.get("IsActive", True) and (kind == "clear" or target) and any(keys):
                bindings.append(
                    {
                        "kind": kind,
                        "id": target,
                        "keys": [k for k in keys if k],
                        "hold": bool(h.get("DeactivateAfterKeyUp")),
                        "seconds": h.get("DeactivateAfterSecondsAmount", 0)
                        if h.get("DeactivateAfterSeconds")
                        else 0,
                    }
                )
        catalog["bindings"] = bindings
        catalog["groups"] = {
            g["Name"]: g.get("Ids", [])
            for g in spec.get("Groups", [])
            if g.get("Target") == "Parameter"
        }
        catalog["tracking"] = {
            row["OutputLive2D"]: [row["OutputRangeLower"], row["OutputRangeUpper"]]
            for row in tracking.get("ParameterSettings", [])
            if all(k in row for k in ("OutputLive2D", "OutputRangeLower", "OutputRangeUpper"))
        }
        # Preserve the author's input calibration as well as asymmetric/reversed outputs.
        catalog["inputs"] = [
            {
                "input": row["Input"],
                "id": row["OutputLive2D"],
                "range": [row["InputRangeLower"], row["InputRangeUpper"]],
                "output": [row["OutputRangeLower"], row["OutputRangeUpper"]],
            }
            for row in tracking.get("ParameterSettings", [])
            if row.get("Input")
            and row.get("OutputLive2D") in catalog["tracking"]
            and all(
                isinstance(row.get(k), (float, int)) and math.isfinite(row[k])
                for k in (
                    "InputRangeLower",
                    "InputRangeUpper",
                    "OutputRangeLower",
                    "OutputRangeUpper",
                )
            )
        ]
        if files.get("Icon"):
            try:
                icon = track(_asset(folder, files["Icon"], ".png"))
            except FileNotFoundError:
                icon = None
            if icon:
                _texture(icon, project / "input.png", 1024)

        def digest_for(limit, source=identity):
            digest = source.copy()
            digest.update(str(limit).encode())
            return digest.hexdigest()

        fingerprint = digest_for(texture_limit)
        existing = read_job(root) if root.exists() else None
        if existing:
            old_limit = existing.get("reference", {}).get("texture_limit", texture_limit)
            if existing.get("source_fingerprint") not in {
                digest_for(old_limit),
                digest_for(old_limit, declared_identity),
            }:
                raise ValueError("该项目 ID 已有其他模型或版本，请选择新 ID")
            current_web = root / TARGETS["web"]
            required = [
                "model/character.moc3",
                "cubism-view.json",
                *(f"model/texture-{i:02d}.png" for i in range(len(textures))),
                *(x["path"] for x in catalog["clips"]),
                *(catalog[k] for k in ("physics", "pose") if k in catalog),
            ]
            if (
                existing.get("import_version") == 4
                and old_limit == texture_limit
                and (current_web / "sdk").is_dir()
                and all(
                    (current_web / name).is_file() and (current_web / name).stat().st_size
                    for name in required
                )
            ):
                for name in VIEW_FILES:
                    old = current_web / name
                    if not old.is_file() or old.read_bytes() != (ASSETS / name).read_bytes():
                        shutil.copyfile(ASSETS / name, web / name)
                        (web / name).replace(current_web / name)
                return root
        prepare_runtime(web / "sdk", sdk_zip)
        for name in VIEW_FILES:
            shutil.copyfile(ASSETS / name, web / name)
        catalog["moc"] = "model/character.moc3"
        shutil.copyfile(moc, web / catalog["moc"])
        for i, src in enumerate(textures):
            name = f"model/texture-{i:02d}.png"
            _texture(src, web / name, texture_limit)
            catalog["textures"].append(name)
        write_json(web / "cubism-view.json", catalog)
        model_title = title or tracking.get("Name") or settings.name[: -len(".model3.json")]
        write_json(
            project / "job.json",
            {
                "id": job_id,
                "title": model_title[:80],
                "kind": "imported_cubism",
                "created": existing["created"] if existing else datetime.now(UTC).isoformat(),
                "import_version": 4,
                "status": "ready",
                "stage": "原生模型试玩",
                "sample": False,
                "auto": False,
                "steps": [],
                "source_fingerprint": fingerprint,
                "reference": {
                    "textures": len(textures),
                    "texture_limit": texture_limit,
                    "hotkeys": len(hotkeys),
                    "expressions": len(catalog["expressions"]),
                    "motions": len(catalog["clips"]),
                    "physics": catalog.get("physicsGroups", 0),
                    "issues": catalog["issues"],
                },
                "artifacts": {"试玩壁纸": TARGETS["web"] + "/index.html"},
            },
        )
        if existing:
            from ..packaging.revisions import exchange_dirs

            exchange_dirs(web, root / TARGETS["web"])
            updated = read_job(project)
            updated["artifacts"] = {**existing.get("artifacts", {}), **updated["artifacts"]}
            write_json(root / "job.json", {**existing, **updated})
        else:
            project.rename(root)
    return root
