"""Production acceptance for a full-body dancer, measured on the shipped runtime."""

import base64
import io
import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

from ..artprep.expressions import EXPRESSION_ART
from ..models.schemas import LayoutManifest
from .native_solver import sample_native
from .review import _chart, _focus, _renderer


def _key(item):
    return (item["id"] + " " + item["name"]).replace("_", "").replace(" ", "").lower()


def _action_video(page, shots, out):
    if not shots:
        return
    # Use the same WASM step (60 Hz) at two evaluations per delivered video frame.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stream = Path(tmp) / "poses.mjpeg"
        with stream.open("wb") as frames:
            for _, settings in shots:
                count = max(1, min(180, round(30 * settings["duration"])))
                for start in range(0, count, 12):
                    pictures = page.evaluate(
                        "v => actionFrames(v)",
                        {
                            "clip": settings["clip"],
                            "frames": min(12, count - start),
                            "reset": start == 0,
                        },
                    )
                    for picture in pictures:
                        frames.write(base64.b64decode(picture))
        target = Path(tmp) / "actions.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "mjpeg",
                "-framerate",
                "30",
                "-i",
                str(stream),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "17",
                "-movflags",
                "+faststart",
                str(target),
            ],
            check=True,
            capture_output=True,
            timeout=120,
        )
        target.replace(out / "actions.mp4")


def measure_performance(web, out, card):
    layout = LayoutManifest.model_validate_json(
        (out.parent / "01_editable_sources/layout_manifest.json").read_bytes()
    )
    face = _focus(
        layout, [l.id for l in layout.layers if "face" in l.tags and not l.reference], 0.05
    )
    layer_info = out / "layers.json"
    features = json.loads(layer_info.read_text()).get("rig_features", {})
    probe = Path(__file__).resolve().parents[1] / "rigging/motion_probe.cjs"
    native = sample_native(
        web,
        probe,
        depends=(probe.with_name("mesh_strain.cjs"), probe.with_name("drapery_response.cjs")),
        config_keys=("partControls",),
        input_files=(layer_info,),
    )
    with _renderer(web) as (page, digest):
        data = page.evaluate("v => characterPerformance(v)", features)
        data["native"] = native
        data["model_sha256"] = digest
        photos = []
        shots = [("Neutral", {})]
        for name, time in [
            ("wave", 0.85),
            ("weightshift", 1.65),
            ("softbend", 1.60),
            ("cheer", 0.68),
            ("legkick", 1.18),
            ("sway", 0.8),
            ("fanflourish", 1.25),
        ]:
            action = next((c for c in data["clips"] if name in _key(c)), None)
            if action:
                shots.append(
                    (
                        action["name"],
                        {"clip": action["id"], "seconds": time, "duration": action["seconds"]},
                    )
                )
        framing = json.loads((web / "wallpaper_config.json").read_bytes()).get("performanceFrame")
        if framing:
            data["full_body_framing"] = {"motion_envelope": framing, "views": {}}
        for label, settings in shots:
            raw = page.evaluate("s => performancePicture(s)", {**settings, "fullBody": True})
            picture = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGBA")
            photos.append((label, picture))
            if framing:
                rect = (
                    picture.getchannel("A").point(lambda alpha: 255 if alpha >= 32 else 0).getbbox()
                )
                data["full_body_framing"]["views"][label] = (
                    [rect[0], rect[1], picture.width - rect[2], picture.height - rect[3]]
                    if rect
                    else None
                )
        _chart([("Live", photos)], out / "review-full-body.png")
        if card.framing == "full_body" and card.motion_profile == "dancer":
            _action_video(page, shots[1:], out)
        expression_photos = []
        data["expression_evidence"] = {}
        for name in ["neutral", *card.expressions]:
            preset = next(
                (c["id"] for c in data["expressions"] if name.replace("_", "") in _key(c)), None
            )
            if name != "neutral" and not preset:
                continue
            if name != "neutral":
                data["expression_evidence"][name] = page.evaluate(
                    "s => expressionEvidence(s)",
                    {"preset": preset, "parameter": EXPRESSION_ART[name][0]},
                )
            raw = page.evaluate("s => performancePicture(s)", {"expression": preset})
            img = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGBA")
            if face:
                sx, sy = img.width / layout.canvas.width, img.height / layout.canvas.height
                img = img.crop(
                    (
                        round(face[0] * sx),
                        round(face[1] * sy),
                        round(face[2] * sx),
                        round(face[3] * sy),
                    )
                )
            expression_photos.append((name, img))
        if len(expression_photos) > 1:
            _chart([("Texture", expression_photos)], out / "review-expressions.png")
    return data


def evaluate_performance(root, web, card, config, report):
    from ..pipeline import write_json
    from .eye_spacing import runtime_folder

    qa = root / "qa"
    data = measure_performance(runtime_folder(root), qa, card)
    data["method"] = (
        "Exported WASM, native model pixels. Each upper arm at 45 parameter units from rest; "
        "95th percentile vertex travel, with opposite arm control. Crouch at 0.5. "
        "Compare two fresh native rigs with still air or 300 px/s² wind after 90 frames. Idle sampled for 720 updates at 60 Hz."
    )
    layout = json.loads((root / "01_editable_sources/layout_manifest.json").read_text())
    toggles = {
        row.get("variant", {}).get("parameter") for row in layout["layers"] if row.get("variant")
    }
    checks = {}
    if card.expressions:
        checks["设计卡表情贴图及可切换预设"] = all(
            EXPRESSION_ART[e][0] in toggles
            and (evidence := data["expression_evidence"].get(e))
            and (evidence["value"] or 0) > 0.5
            and evidence["opacity_changes"]
            for e in card.expressions
        )
    expressive = card.motion_profile in {"lively", "dancer"}
    runtime = runtime_folder(root)
    entry = runtime / "wallpaper.js"
    has_gestures = (runtime / "body-controls.js").is_file() or (
        entry.is_file() and b"body-controls.js" in entry.read_bytes()
    )
    if config.outputs.interactive_wallpaper and (expressive or has_gestures):
        from .wallpaper_interaction import measure_wallpaper_interaction

        interaction = measure_wallpaper_interaction(runtime)
        write_json(qa / "wallpaper-interaction.json", interaction)
        delivered = bool(
            data["model_sha256"] and interaction.get("model_sha256") == data["model_sha256"]
        )
        direct = interaction.get("direct_controls", {})
        if has_gestures:
            checks["实包独立互动与回位"] = delivered and direct.get("status") in {
                "pass",
                "not_applicable",
            }
            if card.framing == "full_body" and card.motion_profile == "dancer":
                checks["全身舞者说话与分侧抬手抬腿"] = delivered and all(
                    direct.get("keyboard", {}).get(gesture, {}).get("status") == "pass"
                    for gesture in ("talk", "arm-left", "arm-right", "leg-left", "leg-right")
                )
        if expressive:
            checks["实包鼠标跟随"] = (
                delivered and interaction.get("pointer", {}).get("status") == "pass"
            )
            clicks = interaction.get("clicks", [])
            checks["头身点击与动作回落"] = (
                delivered
                and interaction.get("click_status") == "pass"
                and not interaction.get("page_errors")
                and len(clicks) >= 2
                and all(c["status"] == "pass" and c.get("returned_to_base") for c in clicks)
                and interaction.get("blank_click", {}).get("status") == "pass"
            )
            if card.scene.mode == "nb3_parallax":
                checks["实包鼠标视差"] = (
                    delivered and interaction.get("parallax", {}).get("status") == "pass"
                )
    if expressive:
        span = data["idle_ranges"].get("ParamAngleX", [0, 0])
        checks["待机头部与躯干三轴实测"] = (
            span[0] <= -10
            and span[1] >= 10
            and all(
                min(data["idle_ranges"].get("ParamBodyAngle" + axis, [0])) < -0.5
                and max(data["idle_ranges"].get("ParamBodyAngle" + axis, [0])) > 0.5
                for axis in "XYZ"
            )
        )
        if config.outputs.vtube_studio:
            ranges = report.get("vtube_tracking_ranges", {})
            checks["VTS 大动态输入映射"] = all(
                (entry := ranges.get(axis, {}).get("output_range"))
                and entry[0] <= -bound
                and entry[1] >= bound
                for axis, bound in zip(
                    [
                        "ParamAngleX",
                        "ParamAngleY",
                        "ParamAngleZ",
                        "ParamBodyAngleX",
                        "ParamBodyAngleY",
                        "ParamBodyAngleZ",
                    ],
                    [30, 22, 20, 7, 7, 7],
                    strict=True,
                )
            )
    if card.framing == "full_body" and card.motion_profile == "dancer":
        from ..pipeline import TARGETS
        from .drapery import measure_drapery

        if framing := data.get("full_body_framing"):
            checks["全身动作取景保留手脚与飘带"] = (
                framing["motion_envelope"]["model_sha256"] == data["model_sha256"]
                and bool(framing["views"])
                and all(margins and min(margins) >= 1 for margins in framing["views"].values())
            )
        h = data["canvas"][1]
        native = data["native"]
        drapery = measure_drapery(root / TARGETS["vtube"] / "character.physics3.json", native)
        drapery["model_sha256"] = data["model_sha256"]
        write_json(qa / "drapery-physics.json", drapery)
        if drapery["flexible_layers"]:
            if config.qa.enable_restack_check:
                matte = report.get("restack_matte") or {}
                checks["深浅背景上的中性还原"] = (
                    matte.get("both_backgrounds_match_pct", 0) >= config.qa.min_restack_fg_match_pct
                )
            checks["发梢或垂饰在躯干回位后继续摆动"] = bool(
                set(drapery["delayed_layers"]) & set(drapery["flexible_layers"])
            )
            checks["长束中段至末梢分时到达峰值"] = bool(
                set(drapery["middle_to_tip_delay_layers"]) & set(drapery["flexible_layers"])
            )
            checks["躯干回位后各发束与披帛的根部保持锚定"] = not drapery["unstable_mounts"]
            if config.outputs.vtube_studio:
                cubism = drapery.get("cubism", {})
                checks["导出摆锤链密度及躯干上下驱动"] = (
                    cubism.get("mean_vertices_including_root", 0) >= 4.5
                    and cubism.get("body_y_groups", 0) >= cubism.get("groups", 1) / 2
                )
        features = json.loads((qa / "layers.json").read_bytes())["rig_features"]
        geometry = native["clip_geometry"]
        grounded = features.get("limb_choreography") == "grounded"
        ranges = native["clip_ranges"]
        if grounded:
            shift = ranges.get("Weight Shift", {}).get("ParamSkelWeight", [0, 0])
            crouch = ranges.get("Soft Knee Bend", {}).get("ParamSkelCrouch", [0, 0])
            wave = ranges.get("Wave", {})
            checks["换重心经过身体两侧"] = shift[0] < -0.10 and shift[1] > 0.10
            checks["屈膝有起伏且能回位"] = crouch[0] < 0.01 and 0.07 <= crouch[1] <= 0.25
            checks["常服手臂自然招手"] = 10 < max(wave.get("ParamArmRA", [0])) <= 32
        else:
            cheer = ranges.get("Cheer", {})
            checks["欢呼时双臂越过60度"] = all(
                max(cheer.get(arm, [0])) > 60 for arm in ("ParamArmLA", "ParamArmRA")
            )
        cloth = [
            mesh
            for sim in features["simulations"]
            if sim["kind"] == "cloth"
            for mesh in sim["meshes"]
        ]
        if cloth:
            cloth_clips = ("Weight Shift", "Soft Knee Bend") if grounded else ("Cheer",)
            checks["全身演出中衣摆无严重塌缩或拉长"] = all(
                (row := geometry.get(name, {}).get(mesh))
                and row["min_projected_area_fraction"] >= 0.72
                and row["max_edge_ratio"] <= 2.0
                for name in cloth_clips
                for mesh in cloth
            )
        feet = [
            mesh
            for bone in features.get("skeleton", {}).get("bones", [])
            if bone["role"] == "FOOT"
            for mesh in bone["drawables"]
        ]
        if grounded:
            legs = {
                mesh
                for bone in features["skeleton"]["bones"]
                if bone["role"] in {"THIGH", "SHIN", "FOOT"}
                for mesh in bone["drawables"]
            }
            checks["换重心与屈膝时腿脚无翻折或异常拉伸"] = bool(legs) and all(
                (row := geometry.get(name, {}).get(mesh))
                and row["min_projected_area_fraction"] >= 0.82
                and row["max_edge_ratio"] <= 1.65
                and row["max_flip_area_fraction"] <= 0.04
                for name in ("Weight Shift", "Soft Knee Bend")
                for mesh in legs
            )
            soles = native["grounded_sole_travel"]
            checks["换重心与屈膝时鞋底接地"] = all(
                len(soles.get(name, {})) >= 2
                and all(max(row.values()) <= max(1.5, h * 0.006) for row in soles[name].values())
                for name in ("Weight Shift", "Soft Knee Bend")
            )
        elif feet or features.get("kick_fit") == "separate_feet":
            kick = geometry.get("LegKick", {})
            expected = 2 if features.get("kick_fit") == "separate_feet" else 1
            checks["踢腿时鞋形稳定"] = len(set(feet)) >= expected and all(
                (row := kick.get(mesh)) and row["max_edge_ratio"] < 1.65 for mesh in feet
            )
        checks["左右手臂分别抬举"] = all(
            (arm := data["arms"].get(side))
            and (arm["travel_px"] or 0) > 0.025 * h
            and (arm["opposite_travel_px"] or 0) < 0.3 * arm["travel_px"]
            for side in ("left", "right")
        )
        checks["屈膝网格位移"] = (data.get("crouch_leg_travel_px") or 0) > 0.002 * h
        checks["全身动作库"] = all(
            any(label in _key(clip) for clip in data["clips"])
            for label in (
                ["wave", "sway", "weightshift", "softbend"]
                if grounded
                else ["wave", "sway", "cheer", "legkick"]
            )
        )
        if card.dynamic_elements:
            # A true live solver must be present and react differently from the baked rig.
            checks["布料或发片实时解算"] = bool(data["advanced"] & 4) and any(
                row["loose_end_mean_px"] > max(0.10, 1.4 * row["fixed_end_mean_px"])
                for row in native["cloth_wind_300_px_s2"]
            )
            checks["全身碰撞体"] = bool(data["advanced"] & 8) and native["colliders"] > 0
    if card.scene.mode != "none" and web:
        scene_path = root / "scene_layers/scene.json"
        planes = (
            json.loads(scene_path.read_text()).get("layers", []) if scene_path.is_file() else []
        )
        checks["独立分景"] = (
            len({p.get("depth") for p in planes}) >= 2
            if card.scene.mode == "nb3_parallax"
            else any(p.get("kind") == "loop_video" for p in planes)
        )
    if config.outputs.video_wallpaper:
        seam = report.get("video_seam", {})
        checks["循环首尾色差小于1"] = seam.get("wrap_mean_rgb_delta", 255) < 1
    if "hand_fan" in card.pose_packs:
        from ..pipeline import TARGETS
        from .pose_packs import measure_pose_pack

        features = json.loads((qa / "layers.json").read_bytes())["rig_features"]
        pack = features.get("pose_packs", {}).get("hand_fan")
        fan = (
            measure_pose_pack(
                runtime,
                root / TARGETS["vtube"] if config.outputs.vtube_studio else None,
                pack,
                qa / "review-hand-fan.png",
                source=root / "01_editable_sources",
            )
            if pack
            else {"status": "missing"}
        )
        checks["执扇替换件互斥、开合和演出"] = fan["status"] == "pass"
        write_json(qa / "pose-packs.json", {"hand_fan": fan})
        data.setdefault("pose_packs", {})["hand_fan"] = fan["status"]
    gesture_artifacts = {}
    if card.arm_gestures:
        from ..pipeline import TARGETS
        from .arm_gestures import measure_arm_gesture

        features = json.loads((qa / "layers.json").read_bytes())["rig_features"].get(
            "pose_packs", {}
        )
        result = {}
        for gesture in card.arm_gestures:
            pack = features.get(gesture.id)
            frame = "review-gesture-" + gesture.id + ".png"
            if pack:
                result[gesture.id] = measure_arm_gesture(
                    runtime,
                    root / TARGETS["vtube"] if config.outputs.vtube_studio else None,
                    pack,
                    features.get("hand_fan"),
                    qa / frame,
                )
                gesture_artifacts[gesture.label + "姿势实拍"] = "qa/" + frame
            checks[gesture.label + "替换、腕动与双手组合"] = bool(
                pack and result[gesture.id]["status"] == "pass"
            )
        write_json(qa / "arm-gestures.json", result)
        gesture_artifacts["邀舞手势实测"] = "qa/arm-gestures.json"
        data["arm_gestures"] = {name: measured["status"] for name, measured in result.items()}
    physics_artifacts = {}
    settings_file = runtime / "wallpaper_config.json"
    settings = json.loads(settings_file.read_bytes()) if settings_file.is_file() else {}
    if (
        config.outputs.interactive_wallpaper
        and (settings.get("simulationBudget") or {}).get("status") == "budgeted"
    ):
        from .web_physics_review import review_web_physics

        measured = review_web_physics(runtime, qa)
        error = measured["mesh_error_in_source_pixels"]["p95"]
        silhouette = min(frame["silhouette_iou"] for frame in measured["matched_frames"])
        reference, optimized = (measured["solver_step_ms"][k]["p50"] for k in ("compiler", "web"))
        data["runtime_simulation"] = {
            "mesh_error_p95_px": error,
            "min_silhouette_iou": silhouette,
            "native_step_ms": [reference, optimized],
            "browser": measured["browser"]["web"],
        }
        checks["实时解算保持轮廓与动作"] = (
            data["model_sha256"] == measured["model_sha256"]
            and error <= min(measured["canvas"]) * 0.01
            and silhouette >= 0.95
        )
        checks["优化后物理单步耗时下降"] = optimized < reference
        physics_artifacts = {
            "实时解算同帧对照": "qa/web-physics.png",
            "垂饰回摆曲线": "qa/web-physics-curves.png",
            "浏览器实际帧间隔与网格误差": "qa/web-physics.json",
        }
    data["checks"] = {k: bool(v) for k, v in checks.items()}
    data["status"] = "pass" if all(checks.values()) else "review"
    write_json(qa / "performance.json", data)
    artifacts = {"全身动作实拍": "qa/review-full-body.png", "动态验收实测": "qa/performance.json"}
    artifacts.update(gesture_artifacts)
    artifacts.update(physics_artifacts)
    if (qa / "drapery-physics.json").is_file():
        artifacts["发梢与垂饰回摆实测"] = "qa/drapery-physics.json"
    if (qa / "wallpaper-interaction.json").is_file():
        artifacts["实时壁纸交互实测"] = "qa/wallpaper-interaction.json"
    if (qa / "review-expressions.png").is_file():
        artifacts["贴图表情实拍"] = "qa/review-expressions.png"
    if (qa / "actions.mp4").is_file():
        artifacts["全身动作试播"] = "qa/actions.mp4"
    if "hand_fan" in card.pose_packs and (qa / "review-hand-fan.png").is_file():
        artifacts["执扇姿势实拍"] = "qa/review-hand-fan.png"
        artifacts["姿势替换实测"] = "qa/pose-packs.json"
    return data, artifacts
