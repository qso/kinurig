"""Check the exported mesh under simultaneous yaw, pitch, roll, gaze, blink, speech and wind."""

import json
import subprocess
from pathlib import Path

from ..rigging.profiles import profile_settings
from .native_solver import sample_native


def measure_head_pose(web: Path, motion_profile: str = "lively", *, features=None) -> dict:
    if features is None:
        evidence = web.parent / "qa/layers.json"
        features = (
            json.loads(evidence.read_bytes()).get("rig_features", {}) if evidence.is_file() else {}
        )
    follow = features.get("material_motion", {}).get("follow_through", {})
    hooks = {
        k: v["root_vertices"]
        for k, v in follow.get("ear_hooks", {}).items()
        if v.get("root_vertices")
    }
    profile = profile_settings(motion_profile)
    script = Path(__file__).with_name("head_geometry.cjs")
    try:
        result = sample_native(
            web,
            script,
            args=(json.dumps(profile.head), json.dumps(hooks, sort_keys=True)),
            depends=(script.parent.parent / "rigging/mesh_strain.cjs",),
        )
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        return {
            "status": "not_measured",
            "reason": (getattr(error, "stderr", None) or str(error))[:500],
        }
    return evaluate_head_samples(result, profile)


def evaluate_head_samples(result, profile):
    if result["status"] == "not_applicable":
        return result
    worst = result["worst"]
    if not {"detail_span_ratio", "detail_outside_face", "eye_pair_contraction"} <= worst.keys():
        result.update(status="review", reason="缺少可测量的可见五官或睁眼姿态")
        return result
    # A closed lid can legitimately collapse and an open mouth can expand.
    # Measure face registration in every pose and iris triangles only while open.
    checks = {
        "visible_detail_span": worst["detail_span_ratio"]["value"] <= 2.5,
        "visible_features_on_face": worst["detail_outside_face"]["value"] <= 0.13,
        "separate_eye_sockets": worst["eye_pair_contraction"]["value"] <= 0.58,
        "usable_yaw": result["yaw_span_face_width"] >= profile.head[0] * 0.002,
        "usable_nod": result["nod_span_face_height"] >= profile.head[1] * 0.001,
    }
    if "orbit_offset_face_width" in worst:
        checks["eye_socket_registration"] = worst["orbit_offset_face_width"]["value"] <= 0.22
    bridge = result.get("nose_parallax_px", {})
    if {"left", "right"} <= bridge.keys():
        width = result["face_width"]
        checks["nose_registration"] = (
            -0.18 * width <= bridge["left"] <= 0.015 * width
            and -0.015 * width <= bridge["right"] <= 0.18 * width
        )
    if irises := result.get("open_iris_geometry"):
        checks["open_iris_surface"] = all(
            iris["max_edge_ratio"] <= 2.5
            and iris["max_flip_area_fraction"] <= 0.15
            and iris["min_projected_area_fraction"] >= 0.25
            for iris in irises.values()
        )
    if "pendant_root_gap" in worst:
        anchor = worst["pendant_root_gap"]
        checks["earring_hinges"] = anchor["delta_px"] <= max(2.5, result["face_width"] * 0.04)
    result.update(status="pass" if all(checks.values()) else "review", checks=checks)
    return result


def render_head_pose_grid(web: Path, manifest_path: Path, output: Path, motion_profile: str):
    """Photograph the center and eight corners through the shipped WebGL renderer."""
    import base64
    import io

    from PIL import Image

    from ..models.schemas import LayoutManifest
    from .review import _chart, _focus, _renderer

    manifest = LayoutManifest.model_validate_json(manifest_path.read_bytes())
    face_ids = [
        layer.id for layer in manifest.layers if "face" in layer.tags and not layer.reference
    ]
    focus = _focus(manifest, face_ids, 0.63)
    if not focus:
        return False
    yaw, pitch, roll = profile_settings(motion_profile).head
    panels = []
    with _renderer(web) as (page, _):
        for y in (-1, 0, 1):
            row = []
            for x in (-1, 0, 1):
                angle_z = -x * roll * 0.45 if y else 0
                values = {
                    "ParamAngleX": x * yaw,
                    "ParamAngleY": y * pitch,
                    "ParamAngleZ": angle_z,
                    "ParamEyeBallX": x,
                    "ParamEyeBallY": y,
                    "ParamMouthOpenY": 0.16 if x else 0,
                    "ParamBodyAngleX": x * yaw / 8,
                    "ParamBodyAngleY": y * pitch / 6,
                    "ParamBodyAngleZ": angle_z / 4,
                    "ParamBodyLean": y * pitch / 10,
                }
                raw = page.evaluate("v => capturePose(v)", values)
                pic = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGBA")
                sx, sy = pic.width / manifest.canvas.width, pic.height / manifest.canvas.height
                crop = tuple(
                    round(coordinate * factor)
                    for coordinate, factor in zip(focus, (sx, sy, sx, sy), strict=True)
                )
                row.append((f"X {x * yaw:+g}  Z {angle_z:+g}", pic.crop(crop)))
            panels.append((f"Y {y * pitch:+g}", row))
    _chart(panels, output)
    return True
