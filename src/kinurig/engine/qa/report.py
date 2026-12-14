"""Evidence used both for refreshes of an existing job and for build acceptance."""

import hashlib
import json
import subprocess
from collections import Counter

from PIL import Image

from ..packaging.tracking import audit_vtube_ids, tracking_ranges
from .body_stance import measure_body_stance, measure_turn_response
from .duplicate_paint import audit_duplicate_paint
from .eye_spacing import measure_eye_spacing, runtime_folder
from .head_lips import measure_lip_transition, measure_mouth_backing
from .head_pose import measure_head_pose, render_head_pose_grid
from .head_turn import measure_lateral_turn
from .review import render_review
from .visual_qa import audit_layout


def control_requirements(requested, controls):
    """Count independent parameter IDs for each requested layer, profile or group."""
    results = []
    for selector, count in Counter(requested).items():
        field, separator, value = selector.partition(":")
        if not separator or field not in {"layer", "profile", "group"} or not value.strip():
            raise ValueError(f"可动要求 {selector} 应使用 layer:ID、profile:类型或 group:分组")
        axes = {c["parameter"] for c in controls if c.get(field) == value}
        results.append(
            {
                "selector": selector,
                "required": count,
                "matched": len(axes),
                "parameters": sorted(axes),
            }
        )
    return results


def evaluate(report, cfg, *, web, controls):
    issues = []
    if cfg.enable_restack_check and report.get("meets_restack_threshold") is not True:
        issues.append("中性分层还原未达到前景阈值或缺少原画")
    if cfg.enable_restack_check:
        for name in ("eyes_and_brows", "mouth"):
            region = report["visible_region_match"].get(name)
            if (
                region
                and region["visible_pixels"] >= 24
                and region["match_pct"] < cfg.min_facial_region_match_pct
            ):
                issues.append(
                    f"{'眼眉' if name == 'eyes_and_brows' else '嘴部'}局部原画还原 {region['match_pct']:.1f}%（目标 {cfg.min_facial_region_match_pct:g}%）"
                )
    checks = [("图层重影", report["duplicate_paint"], {"pass", "not_applicable"})]
    if report.get("portrait_cuts", {}).get("empty"):
        issues.append("可见的面部或头发分件为空 · " + "、".join(report["portrait_cuts"]["empty"]))
    if "mouth_backing" in report:
        checks.append(
            ("牙齿与舌头下方的口腔底画", report["mouth_backing"], {"pass", "not_applicable"})
        )
    if web:
        checks.append(("俯仰眼距", report["eye_spacing"], {"pass"}))
        checks.append(("组合头姿与挂点", report.get("head_pose", {}), {"pass", "not_applicable"}))
        if controls:
            checks.append(("部件独立性", report["part_isolation"], {"pass"}))
        if cfg.enable_magenta_leak_check:
            checks.append(("闭眼闭嘴穿帮", report["magenta_leak_test"], {"pass"}))
    if web and "lip_transition" in report:
        checks.append(("小开口唇色连续性", report["lip_transition"], {"pass", "not_applicable"}))
    if web and "lateral_turn" in report:
        checks.append(("侧转下颌、嘴角与远耳", report["lateral_turn"], {"pass", "not_applicable"}))
    if web and "turn_response" in report:
        checks.append(("转身停稳与衣摆回落", report["turn_response"], {"pass", "not_applicable"}))
    if web and "body_stance" in report:
        checks.append(("全身躯干与双腿姿态", report["body_stance"], {"pass", "not_applicable"}))
    for name, item, accepted in checks:
        if item.get("status") not in accepted:
            issues.append(name + "需要复核（" + item.get("status", "not_measured") + "）")
    if report.get("video_seam", {}).get("status") in {"review", "not_measured"}:
        issues.append("循环视频首尾需要复核")
    for need in report.get("requested_controls", []):
        if need["matched"] < need["required"]:
            issues.append(
                f"可动要求 {need['selector']} 需要 {need['required']} 项，实际 {need['matched']} 项"
            )
    if report.get("missing_vtube_controls"):
        issues.append("直播包缺少声明的独立控制参数")
    bindings = report.get("vtube_bindings", {})
    if bindings.get("truncated_public_parameters") or bindings.get(
        "missing_or_colliding_compiler_aliases"
    ):
        issues.append("直播包存在关键参数截断或编译器映射缺失")
    if report.get("refinement", {}).get("status") == "review":
        issues.append("局部细拆重组超出父层或超过像素误差阈值")
    if report.get("backing_plates", {}).get("status") == "review":
        issues.append("补画后的图层或遮挡关系已变化，请复核底画")
    ownership = report.get("drapery_ownership", {})
    if ownership.get("status") == "review":
        issues.append("披帛与腰带的交叠区域仍有悬空残画，或受检图层已更改")
    if report.get("stance", {}).get("status") == "review":
        issues.append("两只脚尖轮廓明显外展，请复核原画的自然站姿")
    if report.get("eye_paint", {}).get("status") == "review":
        issues.append("眼部真实运行时的注视、独立眨眼或闭眼绘制未通过")
    if (report.get("exposed_collarbones") or {}).get("status") == "review":
        issues.append("原画可见喉颈与锁骨肤色重组失败")
    performance = report.get("performance", {})
    if performance.get("status") == "not_measured":
        issues.append("动态验收未取得实际运行时证据")
    for key, passed in performance.get("checks", {}).items():
        if not passed:
            issues.append("动态验收待复核 · " + key)
    if (acting := report.get("acting_review")) and acting["status"] != "pass":
        issues.extend(acting.get("issues") or ["未获得原生预设动作的完整回放"])
    issues.extend(report.get("turn_review", {}).get("issues", []))
    issues.extend(report.get("strand_review", {}).get("issues", []))
    return issues


def collect(root, config, *, previous=None):
    from ..pipeline import SOURCE, TARGETS, read_job, write_json

    manifest = root / SOURCE / "layout_manifest.json"
    qa = root / "qa"
    state = read_job(root)
    report = audit_layout(manifest, root, config.qa.min_restack_fg_match_pct, face_pair=True)
    if (review := state.get("review")) and review.get("decision") in {"accepted", "revision"}:
        report.update(pose_review=review["decision"], review_note=review.get("note", ""))
    duplicate = audit_duplicate_paint(manifest)
    if not duplicate["overlapping_pairs_checked"]:
        duplicate["status"] = "not_applicable"
    write_json(qa / "duplicate-paint.json", duplicate)
    eyes = measure_eye_spacing(runtime_folder(root))
    isolation = eyes.pop("part_isolation", {"status": "not_measured", "reason": eyes.get("reason")})
    write_json(qa / "eye-spacing.json", eyes)
    write_json(qa / "part-isolation.json", isolation)
    files = {"质量报告": "qa/qa_report.json", "跨层重影检查": "qa/duplicate-paint.json"}
    from .portrait_cuts import inspect_cuts

    cuts, boards = inspect_cuts(manifest, qa)
    report["portrait_cuts"] = cuts
    files.update({title: "qa/" + name for title, name in boards.items()})
    if manifest.with_name("motion-surfaces.json").is_file():
        files["分件与运动规划"] = SOURCE + "/motion-surfaces.json"
    if manifest.with_name("backing-plates.json").exists():
        from ..artprep.occlusion import verify_backings
        from .backing_edges import inspect_edges

        try:
            plates = verify_backings(manifest)
            report["backing_plates"] = {
                "status": "pass",
                "registered_pairs": sum(len(r["behind"]) for r in plates["rules"]),
                "corrections": len(plates.get("traces", [])),
                "crop_edges": inspect_edges(manifest, plates),
            }
        except (ValueError, KeyError, TypeError, OSError) as err:
            report["backing_plates"] = {"status": "review", "reason": str(err)}
        files["底画配准记录"] = SOURCE + "/backing-plates.json"
    backing = report["mouth_backing"] = measure_mouth_backing(manifest)
    if backing["status"] != "not_applicable":
        write_json(qa / "mouth-backing.json", backing)
        files["张嘴底画覆盖"] = "qa/mouth-backing.json"
    if manifest.with_name("portrait-detail.json").is_file():
        files["五官纹理分辨率记录"] = SOURCE + "/portrait-detail.json"
    if (qa / "approved-face.png").is_file():
        files["面部原画与分层重组"] = "qa/approved-face.png"
    web = (runtime_folder(root) / "wallpaper_config.json").is_file()
    details = {}
    if web:
        head = measure_head_pose(
            runtime_folder(root),
            state.get("motion_profile") or "calm",
            features=state.get("rig_features"),
        )
        write_json(qa / "head-pose.json", head)
        report["head_pose"] = {k: v for k, v in head.items() if k not in {"by_mesh", "poses"}}
        files["组合头姿与挂点实测"] = "qa/head-pose.json"
        response = measure_turn_response(runtime_folder(root))
        if response.get("status") != "not_applicable":
            write_json(qa / "turn-response.json", response)
            report["turn_response"] = {k: v for k, v in response.items() if k != "samples"}
            files["转身停稳与衣摆回落实测"] = "qa/turn-response.json"
        body_stance = measure_body_stance(runtime_folder(root))
        if body_stance.get("status") != "not_applicable":
            write_json(qa / "body-stance.json", body_stance)
            report["body_stance"] = {k: v for k, v in body_stance.items() if k != "poses"}
            files["全身躯干与双腿姿态实测"] = "qa/body-stance.json"
        if state.get("motion_profile") in {"lively", "dancer"}:
            from ..rigging.yaw_depth import measure_turn

            projection = measure_turn(runtime_folder(root))
            write_json(qa / "yaw-projection.json", projection)
            if projection.get("status") == "measured":
                files["远近眼宽与鼻唇视差"] = "qa/yaw-projection.json"
        from ..rigging.profiles import profile_settings

        face_yaw = min(35, profile_settings(state.get("motion_profile") or "calm").head[0])
        rig_features = (
            json.loads((qa / "layers.json").read_bytes()).get("rig_features", {})
            if (qa / "layers.json").is_file()
            else {}
        )
        lateral = measure_lateral_turn(
            runtime_folder(root),
            manifest,
            qa / "review-lateral-turn.png",
            previous=runtime_folder(previous) if previous else None,
            yaw=face_yaw,
            ear_mounts=rig_features.get("far_ear_mounts", []),
        )
        report["lateral_turn"] = {k: v for k, v in lateral.items() if k != "samples"}
        if lateral["status"] != "not_applicable":
            write_json(qa / "lateral-turn.json", lateral)
            files["左右转头近景"] = "qa/review-lateral-turn.png"
            files["左右转头实测"] = "qa/lateral-turn.json"
        if (manifest.parent / "eye-paint.json").is_file():
            from .eye_paint import measure_eye_paint

            eye_paint = measure_eye_paint(
                runtime_folder(root), manifest, qa / "review-painted-eyes.png"
            )
            write_json(qa / "painted-eyes.json", eye_paint)
            report["eye_paint"] = eye_paint
            files["眼线、注视及独立眨眼"] = "qa/review-painted-eyes.png"
            files["闭眼绘制与瞳孔位移实测"] = "qa/painted-eyes.json"
        lip = measure_lip_transition(runtime_folder(root), manifest, qa / "review-lips.png")
        report["lip_transition"] = lip
        if lip["status"] != "not_applicable":
            write_json(qa / "lip-transition.json", lip)
            files["说话唇形实测"] = "qa/lip-transition.json"
            if (qa / "review-lips.png").is_file():
                files["说话唇形"] = "qa/review-lips.png"

        if head.get("status") != "not_applicable" and render_head_pose_grid(
            runtime_folder(root),
            manifest,
            qa / "review-head-poses.png",
            state.get("motion_profile") or "calm",
        ):
            files["极限组合头姿"] = "qa/review-head-poses.png"

        try:
            details, views = render_review(
                root,
                config.qa.max_magenta_leak_pixels,
                previous=previous,
                tracer=config.qa.enable_magenta_leak_check,
            )
        except Exception as exc:
            if previous:
                raise
            details = {
                "magenta_leak_test": {
                    "status": "not_measured",
                    "reason": str(exc).splitlines()[0][:300],
                }
            }
        else:
            files.update(views)
            files["运行时姿态及穿帮实测"] = "qa/runtime-review.json"
        files.update(
            {"俯仰眼距实测": "qa/eye-spacing.json", "部件独立性实测": "qa/part-isolation.json"}
        )
    report.update(
        duplicate_paint=duplicate,
        eye_spacing={k: v for k, v in eyes.items() if k != "samples"},
        part_isolation={k: v for k, v in isolation.items() if k != "samples"},
        magenta_leak_test=details.get("magenta_leak_test", {"status": "not_applicable"}),
    )
    if (manifest.parent / "refinement-qa.json").is_file():
        report["refinement"] = json.loads((manifest.parent / "refinement-qa.json").read_text())
    ownership_file = manifest.parent / "drapery-ownership.json"
    if ownership_file.is_file():
        ownership = json.loads(ownership_file.read_bytes())
        pixels = ownership.get("published_layout_rgba_sha256", {})
        expected = pixels or ownership.get("published_layout_assets_sha256", {})
        layers = {
            l.get("id"): l["image"]["path"] for l in json.loads(manifest.read_bytes())["layers"]
        }
        retired = set(ownership.get("removed_layer_ids", ()))
        modified = set(ownership.get("changed_layers", {})).difference(retired)
        stale = sorted(modified.difference(expected))
        for part, fingerprint in expected.items():
            image = (manifest.parent / layers.get(part, "")).resolve()
            if image.is_relative_to(manifest.parent.resolve()) and image.is_file():
                if pixels:
                    with Image.open(image) as raster:
                        actual = hashlib.sha256(raster.convert("RGBA").tobytes()).hexdigest()
                else:
                    with image.open("rb") as stream:
                        actual = hashlib.file_digest(stream, "sha256").hexdigest()
                if actual == fingerprint:
                    continue
            stale.append(part)
        status = ownership.get("status")
        reintroduced = sorted(retired.intersection(layers))
        unresolved = ownership.get("unexplained_residuals", [])
        report["drapery_ownership"] = {
            "status": status
            if status in {"pass", "not_applicable"} and not (stale or reintroduced or unresolved)
            else "review",
            "stale_layers": stale,
            "reintroduced_fragments": reintroduced,
            "unexplained_residuals": unresolved,
        }
        files["披帛与腰带重叠颜料归属"] = str(ownership_file.relative_to(root))
    controls = state.get("part_controls", [])
    brief = root / "agent_brief.json"
    requested = (
        json.loads(brief.read_text()).get("required_controls", []) if brief.is_file() else []
    )
    report["requested_controls"] = control_requirements(requested, controls)
    vtube = root / TARGETS["vtube"]
    if (vtube / "character.vtube.json").is_file():
        report["vtube_tracking_ranges"] = tracking_ranges(vtube)
        ids = audit_vtube_ids(vtube, controls)
        report["vtube_bindings"] = ids
        report["missing_vtube_controls"] = sorted(
            set(ids["missing_moc3_ids"] + ids["unlisted_manual_ids"])
        )
    video = root / TARGETS["video"]
    video_report = video / "video-report.json"
    if video_report.is_file():
        from ..wallpaper.video_composer import verify_video

        delivery = json.loads(video_report.read_text())
        spec = delivery.get("final", {})
        fps = spec.get("fps") or config.routing.video_target_fps
        file = video / f"wallpaper_4k{fps:g}_loop.mp4"
        if file.is_file():
            try:
                measured = verify_video(file, 3840, 2160, fps, delivery["period_seconds"])
            except (KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                report["video_seam"] = {"status": "review", "reason": str(error)[:320]}
            else:
                report["video_seam"] = measured["seam"]
                report["video_seam_source"] = str(file.relative_to(root))
        else:
            report["video_seam"] = {"status": "not_measured", "reason": "正式循环视频缺失"}
    elif (video / "preview.mp4").is_file():
        from ..wallpaper.video_composer import seam_difference

        report["video_seam"] = seam_difference(video / "preview.mp4")
    card = root / "character_spec.json"
    if state.get("mode") == "full_body":
        from .stance import assess_stance

        intent = (
            json.loads(card.read_bytes()).get("stance", "balanced")
            if card.is_file()
            else "authored"
        )
        report["stance"] = assess_stance(manifest, intent)
        write_json(qa / "stance.json", report["stance"])
        if report["stance"]["status"] != "not_applicable":
            files["中性站姿实测"] = "qa/stance.json"
    if card.is_file():
        from playwright.sync_api import Error as BrowserError

        from ..gesture_requests import performance_design
        from ..models.schemas import CharacterSpec
        from .performance import evaluate_performance

        try:
            performance, extra = evaluate_performance(
                root,
                web,
                performance_design(root, CharacterSpec.model_validate_json(card.read_bytes())),
                config,
                report,
            )
        except (
            BrowserError,
            subprocess.SubprocessError,
            RuntimeError,
            ValueError,
            OSError,
            KeyError,
        ) as error:
            report["performance"] = {"status": "not_measured", "error": str(error)[:500]}
        else:
            files.update(extra)
            report["performance"] = {
                k: performance[k] for k in ("status", "checks", "model_sha256")
            }
            for comparison in sorted(qa.glob("review-action-comparison*.json")):
                if not comparison.with_suffix(".png").is_file():
                    continue
                pair = json.loads(comparison.read_text())
                if any(
                    s.get("label") == "Current" and s.get("sha256") == performance["model_sha256"]
                    for s in pair.get("sources", [])
                ):
                    files["动作修订对照 · " + pair["clip"]] = (
                        "qa/" + comparison.with_suffix(".png").name
                    )
    expected = state.get("rig_features", {}).get("acting", {}).get("motions", {})
    if expected and config.outputs.vtube_studio and state.get("motion_profile") == "dancer":
        from playwright.sync_api import Error as PlayerError

        from .acting_review import audit_delivery

        try:
            acting = audit_delivery(root, config, expected)
        except (PlayerError, RuntimeError, ValueError, OSError, KeyError) as error:
            acting = {"status": "not_measured", "error": str(error)[:500]}
        write_json(qa / "acting-review.json", acting)
        files["原生预设动作逐帧核验"] = "qa/acting-review.json"
        report["acting_review"] = {
            "status": acting["status"],
            "samples": acting.get("samples", 0),
            "clips": len(acting.get("clips", [])),
            "issues": acting.get("issues", []),
        }
    # A close-up is useful even when the rig has no authored performance set.
    # Use the actual, local Cubism playback whenever it is available.
    from playwright.sync_api import Error as PortraitPlayerError

    native = qa / "native-view"
    if (native / "cubism-view.json").is_file():
        from .portrait_review import photograph

        try:
            portrait = photograph(native.resolve(), qa / "native-portrait.png")
        except (PortraitPlayerError, RuntimeError, ValueError, OSError, KeyError) as error:
            portrait = {"status": "not_measured", "error": str(error)[:500]}
        write_json(qa / "native-portrait.json", portrait)
        report["portrait_review"] = {
            "status": portrait["status"],
            "poses": len(portrait.get("values", [])),
            "source_roof": backing.get("source_roof", {}),
        }
        files["原生五官取景记录"] = "qa/native-portrait.json"
        if portrait["status"] == "measured":
            files["五官与开口特写"] = "qa/native-portrait.png"
        from . import turn_review

        try:
            follow = (
                state.get("rig_features", {}).get("material_motion", {}).get("follow_through", {})
            )
            turns = turn_review.photograph(
                native, qa / "native-turn-review.png", support=follow.get("temples")
            )
        except (PortraitPlayerError, RuntimeError, ValueError, OSError, KeyError) as error:
            turns = {"status": "not_measured", "error": str(error)[:500]}
        report["turn_review"] = turn_review.summary(
            turns, state.get("rig_features", {}), delivered=vtube / "character.moc3"
        )
        write_json(qa / "native-turn-review.json", turns)
        files["组合头姿与底画实测"] = "qa/native-turn-review.json"
        if turns["status"] == "measured":
            from .edit_map import collect_map

            index = collect_map(
                manifest,
                native,
                vtube,
                turns.get("topology", {}),
                config,
                state.get("part_controls", []),
            )
            report["edit_map"] = index
            if index.get("matched"):
                files["分层与参数编辑索引"] = "qa/edit-map.csv"
                files["网格、贴图与父级参数"] = "qa/edit-map.json"
            files["转头俯仰与后发底画"] = "qa/native-turn-review.png"
    elif config.outputs.vtube_studio:
        from .turn_review import summary as turn_summary

        report["turn_review"] = turn_summary(
            {"status": "not_measured"}, state.get("rig_features", {})
        )
    strands = state.get("rig_features", {}).get("strand_projection")
    if strands and config.outputs.vtube_studio:
        from ..rigging.strand_projection import delivery_evidence

        try:
            proof = delivery_evidence(vtube / "character.moc3", strands)
        except (PortraitPlayerError, RuntimeError, ValueError, OSError, KeyError) as error:
            proof = {
                "status": "not_measured",
                "error": str(error)[:500],
                "issues": ["未能在交付模型复测已校准的前发"],
            }
        write_json(qa / "strand-projection.json", proof)
        report["strand_review"] = proof
        files["前发连续转向实测"] = "qa/strand-projection.json"
    issues = evaluate(
        report, config.qa, web=web or config.outputs.interactive_wallpaper, controls=controls
    )
    report.update(passed=not issues, issues=issues)
    write_json(qa / "qa_report.json", report)
    summary = {
        "passed": not issues,
        "issues": issues,
        "foreground_match_pct": report["restack_foreground_match_pct"],
        "meets_threshold": report["meets_restack_threshold"],
        "export_losses": len(report["export_losses"]),
        "occluded_at_rest": report["occluded_at_rest"],
        "eye_spacing": {"status": eyes["status"], **eyes.get("summary", {})},
        "head_pose": report.get("head_pose", {}).get("status"),
        "lip_transition": report.get("lip_transition", {}).get("status"),
        "stance": report.get("stance", {}).get("status"),
        "part_isolation": isolation["status"],
        "duplicate_paint": duplicate["status"],
        "duplicate_paint_pairs": len(duplicate["suspects"]),
        "review_captions": details.get("captions", {}),
        "magenta_leak": report["magenta_leak_test"]["status"],
    }
    summary["portrait_cuts"] = cuts
    if "edit_map" in report:
        summary["edit_map"] = report["edit_map"]
    if manifest.with_name("edge-matte.json").is_file():
        files["透明边清理记录"] = SOURCE + "/edge-matte.json"
    if "turn_review" in report:
        summary["turn_review"] = report["turn_review"]
    if "strand_review" in report:
        summary["strand_review"] = report["strand_review"]
    if "acting_review" in report:
        summary["acting_review"] = report["acting_review"]
    if "backing_plates" in report:
        summary["backing_plates"] = report["backing_plates"]
    if (manifest.parent / "art-revision.json").is_file():
        from .art_revision import render_redraw

        render_redraw(manifest.parent, qa / "redraw-comparison.png")
        files["局部改画对照"] = "qa/redraw-comparison.png"
        files["局部改画记录"] = SOURCE + "/art-revision.json"
    if (manifest.parent / "split-fidelity.json").is_file():
        files["细拆重组实测"] = SOURCE + "/split-fidelity.json"
    if (qa / "restack.png").is_file():
        files["分层还原对照"] = "qa/restack.png"
    return summary, files
