"""On-disk production jobs shared by the CLI, agents and the local workbench."""

import asyncio
import fcntl
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from .packaging.layout_manifest import validate_layout_manifest_on_disk, write_layout_manifest
from .packaging.psd_builder import build_editable_psd
from .packaging.tracking import tune_face_tracking
from .rigging.psd2live_cli import Psd2LiveCli
from .wallpaper.loop import prepare_baked_loop
from .wallpaper.scenes import prepare_scene, scene_audio
from .wallpaper.video_composer import deliver_video, render_alpha_master
from .wallpaper.web_composer import compose_interactive_wallpaper

SOURCE = "01_editable_sources"
TARGETS = {
    "cubism": SOURCE + "/cubism",
    "web": "02_interactive_wallpaper",
    "video": "03_video_wallpaper",
    "vtube": "04_vtube_studio",
}
ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}\Z")


def write_json(path, data):
    tmp = path.with_name("." + path.name + "." + uuid.uuid4().hex)
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


@contextmanager
def job_lock(root):
    locks = root.parent / ".locks"
    locks.mkdir(exist_ok=True)
    with (locks / (root.name + ".lock")).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("项目正在构建，请等待当前任务完成") from None
        yield


def read_job(root):
    return json.loads((root / "job.json").read_text())


def root_for(cfg, job_id):
    if not ID.fullmatch(job_id):
        raise ValueError("项目 ID 仅支持英文字母、数字、下划线和短横线，最长 64 字符")
    return Path(cfg.project.outputs_dir).resolve() / job_id


def create_job(
    cfg,
    job_id=None,
    *,
    prompt="",
    image=None,
    title="",
    mode="half_body",
    scene_prompt="",
    scene=None,
    auto=False,
    part_plan=None,
    required_controls=(),
    motion_profile=None,
):
    root = root_for(cfg, job_id or uuid.uuid4().hex[:12])
    root.parent.mkdir(exist_ok=True, parents=True)
    if mode not in {"half_body", "full_body"}:
        raise ValueError("未知角色模式")
    if motion_profile is not None and motion_profile not in {"calm", "lively", "dancer"}:
        raise ValueError("动态档位须为 calm、lively 或 dancer")
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        project = Path(tmp) / "project"
        project.mkdir()
        state = {
            "id": root.name,
            "title": (
                title[:60]
                or prompt[:24]
                or (Path(image).stem if isinstance(image, (Path, str)) else "我的角色")
            ),
            "mode": mode,
            "motion_profile": motion_profile or cfg.rigging.motion_profile,
            "created": datetime.now(UTC).isoformat(),
            "stage": "待分层",
            "status": "waiting",
            "steps": [],
            "sample": False,
            "auto": auto,
            "artifacts": {},
            "error": None,
        }
        brief = {
            "character_prompt": prompt,
            "required_controls": list(required_controls),
            "scene_prompt": scene_prompt,
            "mode": mode,
        }
        if part_plan:
            from .artprep.part_plan import copy_plan

            target = project / "work/generation/layer_cuts.json"
            target.parent.mkdir(parents=True)
            copy_plan(Path(part_plan), target)
            brief["required_controls"].extend(
                json.loads(target.read_text()).get("required_controls", [])
            )
        if brief["required_controls"]:
            from .qa.report import control_requirements

            control_requirements(brief["required_controls"], [])
        if image:
            with Image.open(image) as im:
                if im.width * im.height > 16_000_000:
                    raise ValueError("角色图超过 16 MP")
                im.convert("RGBA").save(project / "input.png")
            brief["input_image"] = "input.png"
        if scene:
            (project / "scene_layers").mkdir()
            with Image.open(scene) as im:
                if im.width * im.height > 16_000_000:
                    raise ValueError("场景图超过 16 MP")
                im.convert("RGBA").save(project / "scene_layers/background.png")
        write_json(project / "agent_brief.json", brief)
        write_json(project / "job.json", state)
        if root.exists():
            raise ValueError("项目 ID 已存在，可用 build 继续")
        project.rename(root)
    return root


def import_layout(path, dest):
    m, errors = validate_layout_manifest_on_disk(path)
    if errors:
        raise ValueError("\n".join(errors))
    # Normalize filenames and copy only referenced rasters. Never publish supplied active content.
    (dest / "parts").mkdir(parents=True)
    for i, layer in enumerate(m.layers):
        if (
            max(layer.rect.width, layer.rect.height) > 16384
            or layer.rect.width * layer.rect.height > 16_000_000
        ):
            raise ValueError("图层画布区域过大")
        with Image.open(path.parent / layer.image.path) as im:
            if im.width * im.height > 16_000_000:
                raise ValueError("图层超过 16 MP")
            file = (
                "original.png"
                if layer.reference and not (dest / "original.png").exists()
                else f"parts/{i:04}.png"
            )
            im.convert("RGBA").save(dest / file)
        layer.image.path = file
    for name in (
        "refinement-qa.json",
        "split-fidelity.json",
        "backing-plates.json",
        "part-plan.json",
        "motion-materials.json",
        "motion-surfaces.json",
        "hair-flow.json",
        "expression-art.json",
        "pose-packs.json",
        "source-paint.json",
        "face-finish.json",
        "eye-paint.json",
        "portrait-detail.json",
        "edge-matte.json",
        "rear-curtain-fidelity.json",
        "ownership-fixes.json",
        "drapery-ownership.json",
    ):
        file = path.parent / name
        if file.is_file():
            write_json(dest / name, json.loads(file.read_text()))
    from .qa.art_revision import copy_art_proof

    copy_art_proof(path.parent, dest, (m.canvas.width, m.canvas.height))
    pose_reference = path.parent / "fan-pose-reference.png"
    if (dest / "pose-packs.json").is_file() and pose_reference.is_file():
        with Image.open(pose_reference) as image:
            if image.width * image.height > 16_000_000:
                raise ValueError("姿势原画超过 16 MP")
            image.convert("RGBA").save(dest / pose_reference.name)
    original = path.parent / "character_original.png"
    if original.is_file():
        with Image.open(original) as image:
            if image.width * image.height <= 16_000_000:
                image.convert("RGBA").save(dest / original.name)
    return write_layout_manifest(m, dest / "layout_manifest.json")


def set_acceptance(state):
    issues = state.get("qa", {}).get("issues", [])
    state.update(
        status="needs_review" if issues else "ready",
        stage="待复核 · " + str(len(issues)) + " 项" if issues else "待审片",
    )


def production_config(cfg, root):
    card = root / "character_spec.json"
    if not card.is_file():
        return cfg
    from .models.schemas import CharacterSpec

    spec = CharacterSpec.model_validate_json(card.read_bytes())
    local = cfg.model_copy(deep=True)
    local.routing.character_art_provider = spec.art_provider
    local.routing.scene_background_mode = spec.scene.mode
    local.rigging.motion_profile = spec.motion_profile
    if spec.motion_profile in {"lively", "dancer"}:
        local.qa.min_restack_fg_match_pct = max(93.0, cfg.qa.min_restack_fg_match_pct)
    return local


def write_delivery(root, state):
    from .models.schemas import DeliveryManifest, QAReport

    path = root / "qa/qa_report.json"
    report = json.loads(path.read_text()) if path.is_file() else {}
    summary = state.get("qa", {})
    dye = report.get("magenta_leak_test")
    samples = (
        dye.get("samples", [])
        if isinstance(dye, dict) and dye.get("positive_controls_visible")
        else []
    )

    def closed_pixels(region):
        return max(
            (pose["magenta"] for pose in samples if not pose["open"] and pose["region"] == region),
            default=None,
        )

    document = DeliveryManifest(
        job_id=state["id"],
        title=state["title"],
        mode=state["mode"],
        motion_profile=state.get("motion_profile"),
        status=state["status"],
        review=state.get("review"),
        artifacts=state["artifacts"],
        layers=state.get("layers"),
        part_controls=state.get("part_controls", []),
        editable_sources_dir=SOURCE if (root / SOURCE).is_dir() else None,
        interactive_wallpaper_dir=TARGETS["web"] if (root / TARGETS["web"]).is_dir() else None,
        video_wallpaper_dir=TARGETS["video"] if (root / TARGETS["video"]).is_dir() else None,
        vtube_studio_dir=TARGETS["vtube"] if (root / TARGETS["vtube"]).is_dir() else None,
        costs=state.get("costs", []),
        total_estimated_usd=state.get("estimated_usd", 0),
        unpriced_requests=state.get("unpriced_requests", 0),
        qa=QAReport(
            passed=summary.get("passed", False),
            issues=summary.get("issues", []),
            restack_fg_match_pct=report.get("restack_foreground_match_pct"),
            restack_psnr_db=report.get("restack_psnr_db"),
            magenta_eye_leak_px=closed_pixels("eye"),
            magenta_mouth_leak_px=closed_pixels("mouth"),
            export_losses=report.get("export_losses", []),
            eye_spacing=summary.get("eye_spacing", {}),
            head_pose=report.get("head_pose", {}),
            lip_transition=report.get("lip_transition", {}),
            stance=report.get("stance", {}),
            part_isolation=summary.get("part_isolation"),
            duplicate_paint=summary.get("duplicate_paint"),
            video_seam=report.get("video_seam", {}).get("status"),
            performance=report.get("performance", {}),
            turn_review=summary.get("turn_review"),
            strand_review=summary.get("strand_review"),
        ),
    )
    write_json(root / "manifest.json", document.model_dump(exclude_none=True))


def refresh_qa(root, cfg, previous=None):
    from .qa.report import collect

    if read_job(root).get("kind") == "imported_cubism":
        from .cubism_view.audit import audit_model

        return audit_model(root)
    with job_lock(root):
        state = read_job(root)
        state["qa"], files = collect(root, production_config(cfg, root), previous=previous)
        for label in list(state["artifacts"]):
            if (
                label
                in {
                    "同动作修前修后",
                    "转头俯仰与后发底画",
                    "组合头姿与底画实测",
                    "前发连续转向实测",
                }
                or label.startswith("动作修订对照 · ")
            ) and label not in files:
                del state["artifacts"][label]
        state["artifacts"].update(files)
        set_acceptance(state)
        write_json(root / "job.json", state)
        write_delivery(root, state)
        return state


class Live2DPipeline:
    def __init__(self, cfg, *, previous_rig=None):
        self.cfg = cfg
        self.previous_rig = previous_rig

    async def build(self, root, layout=None, *, previous_rig=None, source_only=False):
        with job_lock(root):
            state = read_job(root)
            if state.get("kind") == "imported_cubism":
                raise ValueError("此项目使用导入的 Cubism 原生模型")
            if (root / "character_spec.json").exists() and not state.get("draft", {}).get(
                "confirmed"
            ):
                raise ValueError("原画仍待确认，请先使用 confirm 或工作台确认当前版本")
            if (
                state["status"] in {"ready", "needs_review"}
                and "qa" in state["steps"]
                and layout is None
            ):
                return state
            if layout and (root / SOURCE).exists():
                raise ValueError("已有角色源，请使用 revise 将候选版本通过质检后切换")
            if not (layout or state.get("auto") or (root / SOURCE).exists()):
                return state

            def stage(text):
                state.update(stage=text, status="running", error=None)
                write_json(root / "job.json", state)

            def done(key, artifacts):
                state["steps"].append(key)
                state["artifacts"].update(artifacts)
                write_json(root / "job.json", state)

            try:
                with tempfile.TemporaryDirectory(prefix=".build-", dir=root) as tmp:
                    worker = Live2DPipeline(
                        production_config(self.cfg, root), previous_rig=previous_rig
                    )
                    await worker._compile(root, Path(tmp), state, layout, stage, done, source_only)
                if source_only:
                    state.update(stage="Source review", status="source")
                else:
                    set_acceptance(state)
            except asyncio.CancelledError:
                state.update(status="failed", error="构建已中断，已完成的阶段可以继续使用")
                raise
            except Exception as exc:
                state.update(status="failed", error=type(exc).__name__)
                raise
            finally:
                from .providers import record_costs

                record_costs(root, state)
                write_json(root / "job.json", state)
                if state["status"] in {"ready", "needs_review"}:
                    write_delivery(root, state)
            return state

    async def _compile(self, root, tmp, state, layout, stage, done, source_only=False):
        source = root / SOURCE
        manifest = source / "layout_manifest.json"
        project = source / "character.psd2live"
        if "source" not in state["steps"]:
            stage("整理角色分层")
            if not source.exists():
                draft = tmp / "source"
                if layout:
                    p = import_layout(Path(layout), draft)
                    concept = state.get("draft", {})
                    if concept.get("confirmed"):
                        approved = root / "input.png"
                        with approved.open("rb") as file:
                            if hashlib.file_digest(file, "sha256").hexdigest() != concept["sha256"]:
                                raise ValueError("项目原画与确认版本的指纹不一致")
                        shutil.copyfile(approved, draft / "character_original.png")
                elif state.get("auto"):
                    from .generation import prepare_generated
                    from .qa.paint_repair import repair_generated_duplicates

                    p = await prepare_generated(self.cfg, root, draft, stage)
                    await asyncio.to_thread(
                        repair_generated_duplicates, p, self.cfg.qa.max_auto_fix_rounds
                    )
                    if (
                        state.get("motion_profile") == "dancer"
                        and not (draft / "motion-surfaces.json").exists()
                    ):
                        from .artprep.preflight import prepare_motion

                        stage("按关节、材质和遮挡范围规划分件")
                        report = await asyncio.to_thread(prepare_motion, p)
                        state["surface_review"] = (
                            report["plan"]["review"] + report["articulation"]["review"]
                        )
                    from .artprep.portrait_detail import prepare_portrait

                    stage("核对五官原生密度与局部超分")
                    state["portrait_detail"] = await asyncio.to_thread(
                        prepare_portrait, p, self.cfg.routing.portrait_detail
                    )
                    from .artprep.edge_matte import clean_silhouette

                    stage("核对原画和拆件轮廓，清理白底残色")
                    state["edge_matte"] = await asyncio.to_thread(clean_silhouette, p)
                else:
                    raise ValueError("Supply a layout or confirm a drawing")
                m, errors = validate_layout_manifest_on_disk(p)
                if errors:
                    raise ValueError("\n".join(errors))
                build_editable_psd(m, draft, draft / "character.psd")
                draft.rename(source)
            m, _ = validate_layout_manifest_on_disk(manifest)
            state["layers"] = len([x for x in m.layers if not x.reference])
            done(
                "source",
                {
                    "分层 PSD": f"{SOURCE}/character.psd",
                    "Layout 清单": f"{SOURCE}/layout_manifest.json",
                },
            )
        if source_only:
            return
        if "rig" not in state["steps"]:
            from .qa.portrait_cuts import inspect_cuts

            stage("检查五官与头发的拆分、透明边和张口底画")
            cuts, boards = await asyncio.to_thread(inspect_cuts, manifest, root / "qa")
            state["portrait_cuts"] = cuts
            state["artifacts"].update({title: "qa/" + name for title, name in boards.items()})
            stage("绑定与九姿态渲染")
            from .rigging.paint_rehearsal import rehearse_registered_paint
            from .rigging.rehearsal import bind_with_rehearsal

            retained = None
            if self.previous_rig is not None and any(
                manifest.with_name(name).is_file()
                for name in ("drapery-ownership.json", "backing-plates.json")
            ):
                stage("核验改画能否沿用原绑定")
                try:
                    retained = await rehearse_registered_paint(
                        self.cfg, self.previous_rig, manifest, tmp
                    )
                except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
                    state["paint_rehearsal"] = {"route": "rebind", "reason": str(error)[:500]}
            if retained is None:
                if state.get("stage") == "核验改画能否沿用原绑定":
                    stage("重新绑定并验证网格与姿态")
                rig_folder, info = await bind_with_rehearsal(
                    self.cfg,
                    manifest,
                    tmp,
                    state.get("motion_profile", "calm"),
                    stage,
                    previous=self.previous_rig,
                )
            else:
                rig_folder, info = retained
            state["motion"] = info.pop("motion")
            state["rig_features"] = info.get("rig_features", {})
            state["part_controls"] = info.pop("part_controls")
            qa = root / "qa"
            qa.mkdir(exist_ok=True)
            write_json(qa / "layers.json", info)
            (rig_folder / "poses.png").replace(qa / "poses.png")
            (rig_folder / "diagonal.png").replace(qa / "diagonal.png")
            eye_artifacts = {}
            certificate = rig_folder / "registered-paint.json"
            if certificate.is_file():
                certificate.replace(qa / certificate.name)
                eye_artifacts["改画前后绑定核验"] = "qa/" + certificate.name
            if (rig_folder / "eyes.png").is_file():
                (rig_folder / "eyes.png").replace(qa / "eyes.png")
                eye_artifacts["转头与眨眼近景"] = "qa/eyes.png"
            if (rig_folder / "skin.psd2live").is_file():
                (rig_folder / "skin.psd2live").replace(source / "skin.psd2live")
                eye_artifacts["骨架与权重源工程"] = f"{SOURCE}/skin.psd2live"
            (rig_folder / "character.psd2live").replace(project)
            done(
                "rig",
                {
                    "九姿态检查": "qa/poses.png",
                    "组合转头": "qa/diagonal.png",
                    "绑定、骨架与材质": "qa/layers.json",
                    "绑定工程": f"{SOURCE}/character.psd2live",
                    **eye_artifacts,
                },
            )
        cli = Psd2LiveCli(self.cfg.rigging)
        cfg = self.cfg.outputs
        grouped = source / "grouped.psd2live"
        features = state.get("rig_features", {})
        if (
            manifest.with_name("motion-surfaces.json").is_file()
            and (cfg.editable_sources or cfg.vtube_studio)
            and not (grouped.is_file() and features.get("part_groups"))
        ):
            from .rigging.native_parts import organize

            stage("写入 Cubism 原生部件分组")
            await organize(self.cfg, project, grouped, manifest, features)
            qa_file = root / "qa" / "layers.json"
            layer_info = json.loads(qa_file.read_bytes())
            layer_info["rig_features"] = features
            write_json(qa_file, layer_info)
            state["artifacts"]["分组导出工程"] = f"{SOURCE}/grouped.psd2live"
            write_json(root / "job.json", state)
        stages = [
            (cfg.editable_sources, "cubism", "cmo3", "Cubism 工程"),
            (cfg.vtube_studio, "vtube", "vtube-studio", "VTube Studio"),
            (cfg.interactive_wallpaper, "web", "web", "交互壁纸"),
            (cfg.video_wallpaper, "video", "mov", "视频壁纸"),
        ]
        scene = None
        for enabled, key, target, label in stages:
            if not enabled or key in state["steps"]:
                continue
            stage("导出" + label)
            dest = root / TARGETS[key]
            archive = root / (key + ".zip")
            if not dest.exists():
                exports = tmp / key
                exports.mkdir()
                options = {}
                model = (
                    grouped
                    if key in {"cubism", "vtube"}
                    and grouped.is_file()
                    and features.get("part_groups")
                    else project
                )
                if key in {"video", "web"} and scene is None:
                    scene = await prepare_scene(self.cfg, root)
                if key == "video":
                    model, clip_id, duration = await prepare_baked_loop(
                        cli, self.cfg.rigging, project, tmp
                    )
                    native = self.cfg.routing.video_upscale_engine == "none"
                    fps = self.cfg.routing.video_target_fps
                    options = {
                        "clip": clip_id,
                        "physics": "false",
                        "size": "2160" if native else "1080",
                        "fps": str(fps if native else min(30, fps)),
                    }
                if key == "video":
                    await asyncio.to_thread(
                        render_alpha_master, cli, model, exports, options, duration
                    )
                else:
                    await asyncio.to_thread(
                        cli.export_target, model, target, exports, options=options
                    )
                if key == "vtube":
                    from .rigging.physics_polish import polish_exported_physics3

                    polish_exported_physics3(exports / "character.physics3.json")
                if key == "vtube" and self.cfg.rigging.vtube_tracking_profile not in {
                    "compiler",
                    "raw",
                }:
                    mapping = self.cfg.rigging.vtube_tracking_profile
                    tune_face_tracking(
                        exports,
                        state.get("motion_profile", "calm") if mapping == "studio" else mapping,
                        parameter_ranges=state.get("rig_features", {}).get("parameter_ranges"),
                        pose_packs=state.get("rig_features", {}).get("pose_packs"),
                    )
                if key == "web":
                    planes, color, particles = scene
                    compose_interactive_wallpaper(
                        exports,
                        planes,
                        exports,
                        state["title"],
                        controls=state.get("part_controls", []),
                        pose_packs=state.get("rig_features", {}).get("pose_packs"),
                        motion_profile=state.get("motion_profile", "calm"),
                        base_color=color,
                        particles=particles,
                    )
                if key == "video":
                    planes, color, _ = scene
                    await deliver_video(
                        self.cfg,
                        next(exports.glob("*.mov")),
                        planes,
                        exports,
                        duration,
                        color,
                        await scene_audio(self.cfg, root / "scene_layers"),
                    )
                exports.rename(dest)
            if key == "video" and not cfg.video_archive:
                files = {label: TARGETS[key] + "/preview.mp4"}
            else:
                if key == "video":
                    with ZipFile(tmp / "video.zip", "w") as bundle:
                        for media in sorted(dest.rglob("*")):
                            if media.is_file():
                                bundle.write(media, media.relative_to(dest))
                else:
                    shutil.make_archive(str(tmp / key), "zip", dest)
                (tmp / (key + ".zip")).replace(archive)
                files = {label: archive.name}
            if key == "web":
                files["试玩壁纸"] = TARGETS[key] + "/index.html"
            if key == "vtube" and (dest / "character.studioIdle.motion3.json").is_file():
                files["待机动作曲线"] = TARGETS[key] + "/character.studioIdle.motion3.json"
            if key == "video":
                files["视频预览"] = TARGETS[key] + "/preview.mp4"
                files["透明视频母带"] = TARGETS[key] + "/" + next(dest.glob("*.mov")).name
                if (dest / "video-report.json").is_file():
                    final = next(dest.glob("wallpaper_4k*_loop.mp4"))
                    files["4K 循环壁纸"] = f"{TARGETS[key]}/{final.name}"
                    if not cfg.video_archive:
                        files[label] = files["4K 循环壁纸"]
                    files["视频规格与循环实测"] = TARGETS[key] + "/video-report.json"
            done(key, files)
        if cfg.vtube_studio:
            from .cubism_view.importer import stage_exported_view
            from .cubism_view.runtime import runtime_cache

            # A locally installed Studio SDK can rehearse the VTS export offline.
            # The downloadable wallpaper uses its independent MIT player.
            native = root / "qa/native-view"
            package = root / TARGETS["vtube"]
            catalog = native / "cubism-view.json"
            native_stale = (
                not catalog.exists()
                or "inputs" not in json.loads(catalog.read_bytes())
                or any(
                    file.stat().st_mtime_ns > catalog.stat().st_mtime_ns
                    for file in package.rglob("*")
                    if file.is_file()
                )
            )
            if native_stale and (runtime_cache() / "core.js").is_file():
                rehearsal = await asyncio.to_thread(
                    stage_exported_view, self.cfg, root, tmp / "viewer"
                )
                if native.exists():
                    shutil.rmtree(native)
                rehearsal.rename(native)
        if "qa" not in state["steps"] and not cfg.interactive_wallpaper:
            evidence = root / "qa/runtime"
            if not (evidence / "wallpaper_config.json").is_file():
                test_runtime = tmp / "qa-runtime"
                test_runtime.mkdir()
                await asyncio.to_thread(cli.export_target, project, "web", test_runtime)
                compose_interactive_wallpaper(
                    test_runtime,
                    [],
                    test_runtime,
                    state["title"],
                    controls=state.get("part_controls", []),
                    pose_packs=state.get("rig_features", {}).get("pose_packs"),
                    motion_profile=state.get("motion_profile", "calm"),
                )
                test_runtime.replace(evidence)
        if "qa" not in state["steps"]:
            stage("检查分层还原、重影与俯仰眼距")
            from .qa.report import collect

            state["qa"], files = await asyncio.to_thread(collect, root, self.cfg)
            done("qa", files)
        if "bundle" not in state["steps"]:
            stage("打包可编辑源文件")
            shutil.make_archive(str(tmp / "sources"), "zip", source)
            with ZipFile(tmp / "sources.zip", "a", compression=ZIP_DEFLATED) as bundle:
                if state.get("qa", {}).get("edit_map", {}).get("matched"):
                    for name in ("edit-map.csv", "edit-map.json"):
                        bundle.write(root / "qa" / name, name)
                for name in ("character_spec.json", "performance_request.json"):
                    if (root / name).is_file():
                        bundle.write(root / name, name)
            if (root / "scene_layers").is_dir():
                with ZipFile(tmp / "sources.zip", "a", compression=ZIP_DEFLATED) as archive:
                    for path in sorted((root / "scene_layers").rglob("*")):
                        if (
                            path.is_file()
                            and not path.is_symlink()
                            and path.suffix.lower()
                            in {
                                ".png",
                                ".webp",
                                ".jpg",
                                ".jpeg",
                                ".mp4",
                                ".webm",
                                ".mov",
                                ".wav",
                                ".mp3",
                                ".aac",
                                ".m4a",
                                ".json",
                            }
                        ):
                            archive.write(path, path.relative_to(root))
            (tmp / "sources.zip").replace(root / "sources.zip")
            done("bundle", {"完整角色源文件": "sources.zip"})
