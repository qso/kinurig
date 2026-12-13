"""Exercise the motion settings and their exported mesh response on an original full-body fixture."""

import asyncio
import json
import shutil
import subprocess
from itertools import pairwise
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from kinurig.engine.config import load_config
from kinurig.engine.packaging.tracking import tune_face_tracking
from kinurig.engine.qa.body_stance import measure_body_stance
from kinurig.engine.qa.eye_spacing import measure_eye_spacing
from kinurig.engine.qa.head_pose import measure_head_pose
from kinurig.engine.rigging import performance
from kinurig.engine.rigging.eye_calibration import stabilize_pitch
from kinurig.engine.rigging.foot_calibration import stabilize_footwear
from kinurig.engine.rigging.idle import ambient_clip
from kinurig.engine.rigging.lips import mouth_transition
from kinurig.engine.rigging.profiles import profile_settings
from kinurig.engine.rigging.psd2live_cli import Psd2LiveCli
from kinurig.engine.rigging.psd2live_mcp import Psd2LiveMcpSession


@pytest.mark.parametrize("profile", ["calm", "lively", "dancer"])
def test_clip_returns_to_its_drawn_position_and_matches_profile(profile):
    clip = ambient_clip(motion_profile=profile)
    curves = {c["parameter"]: c["keys"] for c in clip["curves"]}
    for keys in curves.values():
        assert keys[0]["time"] == 0 and keys[-1]["time"] == 12
        assert keys[-1]["value"] == pytest.approx(keys[0]["value"])
        assert all(a["time"] < b["time"] for a, b in pairwise(keys))
    turn = max(k["value"] for k in curves["ParamAngleX"])
    assert turn == pytest.approx(profile_settings(profile).idle_head[0], abs=0.12)
    assert ("ParamSkelWeight" in curves) == (profile == "dancer")
    assert "ParamSkelCrouch" not in curves
    assert curves["ParamEyeLOpen"] != curves["ParamEyeROpen"]


def test_tracking_uses_compiled_ranges_and_keeps_bindings_unique(tmp_path):
    mappings = [
        {
            "OutputLive2D": "ParamAngleX",
            "Input": "FaceAngleX",
            "OutputRangeLower": -45,
            "OutputRangeUpper": 45,
        },
        {
            "OutputLive2D": "ParamEyeLOpen",
            "Input": "EyeOpenLeft",
            "OutputRangeLower": 0,
            "OutputRangeUpper": 1,
        },
        {
            "OutputLive2D": "ParamEyeLSmile",
            "Input": "MouthSmile",
            "OutputRangeLower": 0,
            "OutputRangeUpper": 1,
        },
    ]
    (tmp_path / "character.cdi3.json").write_text(
        json.dumps({"Parameters": [{"Id": "ParamExprBlush"}, {"Id": "ParamMouthFunnel"}]})
    )
    mappings.append(
        {
            "OutputLive2D": "ParamMouthOpenY",
            "Input": "MouthOpen",
            "OutputRangeLower": 0,
            "OutputRangeUpper": 1,
        }
    )
    f = tmp_path / "character.vtube.json"
    f.write_text(json.dumps({"ParameterSettings": mappings}))
    for _ in range(2):
        tune_face_tracking(
            tmp_path,
            "dancer",
            {"ParamEyeLOpen": [0, 1.6], "ParamAngleX": [-35, 35], "ParamMouthFunnel": [0, 1]},
        )
    result = json.loads(f.read_text())["ParameterSettings"]
    assert [m["OutputRangeUpper"] for m in result] == [35, 1.6, 1, 1, 0.65, 1]
    assert result[-1]["Input"] == "MouthFunnel" and result[-1]["OutputLive2D"] == "ParamMouthFunnel"


def test_solver_preserves_both_sides_when_several_long_ribbons_share_one_side():
    layers, info = [], {}
    for index, (side, height) in enumerate(
        [("left", 210), ("left", 190), ("left", 170), ("left", 150), ("right", 120)]
    ):
        key = f"sash_{index}"
        layers.append(
            {
                "id": key,
                "name": key,
                "tags": ["bottom", "ribbon", side],
                "group": "Body/SwingRibbon",
            }
        )
        info[key] = {"bounds": [20, 20, 48, 20 + height]}
    chosen = performance._cloth_layers(layers, {"height": 1000}, info)
    assert {layer["id"] for layer in chosen["ribbon"]} == {"sash_0", "sash_1", "sash_2", "sash_4"}


def test_lip_transition_follows_painted_volume_in_canvas_space(tmp_path):
    skin_color = (151, 109, 83, 255)
    face = {
        "tags": ["face"],
        "image": {"path": "face.png"},
        "rect": {"left": 25, "top": 14, "width": 90, "height": 110},
    }
    closed = {
        "tags": ["mouth", "closed"],
        "image": {"path": "lip.png"},
        "rect": {"left": 40, "top": 69, "width": 42, "height": 18},
    }
    layers = [face, closed, {"tags": ["mouth", "open"]}]
    Image.new("RGBA", (180, 220), skin_color).save(tmp_path / "face.png")
    # An opaque skin border around a thin lip line must not count as lip volume.
    sprite = Image.new("RGBA", (84, 36), skin_color)
    draw = ImageDraw.Draw(sprite)
    draw.line((4, 17, 80, 17), fill=(37, 29, 25), width=2)
    sprite.save(tmp_path / "lip.png")
    assert mouth_transition(layers, tmp_path)["mode"] == "native"
    draw.ellipse((5, 5, 79, 31), fill=(92, 52, 132))
    sprite.save(tmp_path / "lip.png")
    blend = mouth_transition(layers, tmp_path)
    assert blend["mode"] == "painted_crossfade"
    assert blend["closed_visibility"][0] == [0, 1] and blend["closed_visibility"][-1] == [1, 0]
    lip_art = [{"tags": ["mouth", "open", side]} for side in ("upperlip", "lowerlip")]
    detailed = mouth_transition(layers + lip_art, tmp_path)
    assert detailed["mode"] == "layered_lips"
    assert detailed["closed_visibility"][-2] == [0.06, 0]
    assert mouth_transition([face, *lip_art], tmp_path) == {"mode": "layered_lips"}


def studio_figure(root):
    layers = []

    def part(name, tags, rect, color=(125, 87, 150), group="Body"):
        x, y, w, h = rect
        image = Image.new("RGBA", (w, h))
        ImageDraw.Draw(image).ellipse((0, 0, w - 1, h - 1), fill=(*color, 255))
        image.save(root / (name + ".png"))
        layers.append(
            {
                "id": name,
                "name": name,
                "tags": tags,
                "group": group,
                "image": {"path": name + ".png", "width": w, "height": h},
                "rect": {"left": x, "top": y, "width": w, "height": h},
            }
        )

    part("outer_hair_l", ["hair", "back", "left"], (154, 30, 22, 155), group="Hair/SwingHair")
    part("neck", ["neck"], (114, 86, 28, 50))
    part("shirt", ["top"], (92, 115, 72, 112))
    part("skirt", ["bottom"], (78, 198, 100, 45))
    for x, side in [(148, "left"), (88, "right")]:
        part(
            "ribbon_" + side, ["bottom", "ribbon", side], (x, 202, 14, 64), group="Body/SwingRibbon"
        )
    for x, side, suffix in [(165, "left", "l"), (60, "right", "r")]:
        part("arm_" + suffix, ["arm", side], (x, 118, 28, 144))
    for x, side, suffix in [(132, "left", "l"), (92, "right", "r")]:
        part("leg_" + suffix, ["leg", side], (x, 211, 30, 138))
        part("foot_" + suffix, ["foot", side], (x - 2, 335, 33, 20))
    for x, side in [(162, "left"), (80, "right")]:
        part("ear_" + side, ["ear", side], (x, 58, 13, 22), (245, 210, 180))
        part(
            "ear_drop_" + side,
            ["ear", "accessory", "pendant", side],
            (x + 2, 78, 11, 18),
            (220, 181, 82),
        )
    part("face", ["face"], (86, 25, 84, 90), (245, 210, 180))
    for x, side, suffix in [(138, "left", "l"), (99, "right", "r")]:
        part("white_" + suffix, ["eye", "white", side], (x, 58, 22, 13), (244, 241, 230))
        part("iris_" + suffix, ["eye", "iris", side], (x + 6, 59, 10, 11), (83, 96, 95))
        part("lash_" + suffix, ["eye", "lash", side], (x, 56, 23, 5), (33, 37, 31))
        part("closed_" + suffix, ["eye", "closed", side], (x, 62, 21, 4), (33, 37, 31))
    part("lip", ["mouth", "closed"], (117, 92, 23, 4), (110, 60, 61))
    part("mouth", ["mouth", "open"], (116, 89, 24, 12), (145, 55, 62))
    f = root / "layout.json"
    f.write_text(
        json.dumps(
            {
                "format": "psd2live-layout",
                "version": 1,
                "name": "Full-body motion fixture",
                "canvas": {"width": 256, "height": 384},
                "layers": layers,
            }
        )
    )
    return f


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", ["lively", "dancer"])
async def test_native_runtime_performs_whole_body_clip_and_anchored_cloth(tmp_path, profile):
    config = load_config()
    cfg = config.rigging
    if not Path(cfg.psd2live_bin).is_file() or not shutil.which("node"):
        pytest.skip("The native motion integration test requires PSD2Live and Node")
    layout = studio_figure(tmp_path)
    project = tmp_path / "character.psd2live"
    async with Psd2LiveMcpSession(cfg, tmp_path / "store") as s:
        result = await s.import_layout_and_rig(
            layout, project, tmp_path / "poses.png", motion_profile=profile
        )
    web = tmp_path / "probe"
    web.mkdir()
    Psd2LiveCli(cfg).export_target(project, "web", web)
    features = tmp_path / "features.json"
    features.write_text(json.dumps(result["rig_features"]))
    report = json.loads(
        await asyncio.to_thread(
            subprocess.check_output,
            [
                "node",
                Path(performance.__file__).with_name("motion_probe.cjs"),
                web,
                features,
            ],
            timeout=90,
        )
    )
    assert report["advanced_flags"] & 13 == 13 and report["colliders"] >= 1
    assert len(report["limbs"]) == 4
    assert all(limb["max_vertex_travel_px"] > 2 for limb in report["limbs"])
    cloth = report["cloth_wind_300_px_s2"][0]
    assert cloth["loose_end_mean_px"] > cloth["fixed_end_mean_px"] + 0.2
    idle = report["clip_ranges"]["Studio Idle"]
    assert idle["ParamAngleX"][0] < -10 < 10 < idle["ParamAngleX"][1]
    assert all(idle["ParamBodyAngle" + axis][1] > 2 for axis in "XYZ")
    assert 10 < report["clip_ranges"]["Wave"]["ParamArmRA"][1] < 32
    groups = {sim["id"]: sim for sim in result["rig_features"]["simulations"]}
    assert set(groups["Silk"]["layers"]) == {"ribbon_left", "ribbon_right"}
    assert groups["Hem"]["layers"] == ["skirt"]
    for mesh in groups["Hem"]["meshes"] + groups["Silk"]["meshes"]:
        metric = report["clip_geometry"]["Weight Shift"][mesh]
        assert metric["min_projected_area_fraction"] > 0.72
        assert metric["max_edge_ratio"] < 2
    shift = report["clip_ranges"]["Weight Shift"]["ParamSkelWeight"]
    assert shift[0] < -0.1 < 0.1 < shift[1]
    bend = report["clip_ranges"]["Soft Knee Bend"]["ParamSkelCrouch"]
    assert bend[0] < 0.01 and 0.07 < bend[1] <= 0.25
    (web / "wallpaper_config.json").write_text(
        json.dumps({"modelPath": next(web.glob("*.p2lrt")).name})
    )
    stance = measure_body_stance(web)
    assert stance["status"] == "pass", stance
    assert all(stance["checks"].values()), stance
    assert "LegKick" not in report["clip_ranges"]
    assert max(abs(v) for delta in report["iris_size_delta_px"].values() for v in delta) > 0.1
    head = await asyncio.to_thread(measure_head_pose, web, profile)
    assert head["status"] == "pass", head.get("worst")
    assert head["profile_poses"] == 125 and head["poses"] == 145
    assert head["checks"]["eye_socket_registration"] and head["checks"]["earring_hinges"]
    assert len(result["rig_features"]["earring_anchors"]) == 2
    if profile == "dancer":
        (web / "wallpaper_config.json").write_text(
            json.dumps(
                {
                    "modelPath": "character.p2lrt",
                    "motionProfile": profile,
                    "partControls": result["part_controls"],
                }
            )
        )
        initial = await asyncio.to_thread(measure_eye_spacing, web)
        verified = await stabilize_pitch(config, tmp_path, result, profile, initial)
        assert verified["status"] == "pass", verified.get("summary")
        assert verified["summary"]["profile_pitch_drift_pct"] < 3
        assert verified["checks"]["nod_moves_eyes"] and verified["checks"]["gaze_moves_inside_eye"]
        ankles = await stabilize_footwear(config, tmp_path, result)
        assert ankles["status"] == "not_applicable"
        feet = [
            mesh
            for bone in result["rig_features"]["skeleton"]["bones"]
            if bone["role"] == "FOOT"
            for mesh in bone["drawables"]
        ]
        for name in ("Weight Shift", "Soft Knee Bend"):
            assert all(
                report["clip_geometry"][name][mesh]["max_edge_ratio"] <= 1.65 for mesh in feet
            )
