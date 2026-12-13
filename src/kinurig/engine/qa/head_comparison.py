"""Photograph two exported rigs at identical compound poses and framing."""

import base64
import io
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from ..models.schemas import LayoutManifest
from ..rigging.profiles import profile_settings
from .head_pose import measure_head_pose
from .review import _chart, _focus, _renderer


def render_comparison(old_web, new_web, layout, output, profile):
    manifest = LayoutManifest.model_validate_json(layout.read_bytes())
    focus = _focus(
        manifest, [e.id for e in manifest.layers if "face" in e.tags and not e.reference], 0.7
    )
    if not focus:
        return False
    yaw, pitch, roll = profile_settings(profile).head
    poses = [(yaw, -pitch, -roll / 3), (-yaw * 0.65, pitch, roll / 3)]
    frames = [(f"X {x:+.0f}  Y {y:+.0f}  Z {z:+.0f}", []) for x, y, z in poses]
    for label, directory in [("Before", old_web), ("After", new_web)]:
        with _renderer(directory) as (page, _):
            for (_, row), (x, y, z) in zip(frames, poses, strict=True):
                raw = page.evaluate(
                    "v => capturePose(v)",
                    {
                        "ParamAngleX": x,
                        "ParamAngleY": y,
                        "ParamAngleZ": z,
                        "ParamEyeBallX": x / yaw,
                        "ParamEyeBallY": y / pitch,
                        "ParamMouthOpenY": 0.16,
                    },
                )
                im = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGBA")
                sx, sy = im.width / manifest.canvas.width, im.height / manifest.canvas.height
                rect = [round(v * f) for v, f in zip(focus, (sx, sy, sx, sy), strict=True)]
                row.append((label, im.crop(rect)))
    _chart(frames, output)
    return True


def compare_to_revision(root, previous):
    from ..pipeline import SOURCE, TARGETS, job_lock, read_job, write_delivery, write_json

    with job_lock(root):
        current = read_job(root)
        baseline = read_job(previous)
        if previous.resolve() == root.resolve() or baseline["id"] != current["id"]:
            raise ValueError("请选择同一角色的历史项目目录")
        paths = [directory / TARGETS["web"] for directory in (previous, root)]
        profile = current.get("motion_profile") or "calm"
        measurements = [measure_head_pose(path, profile) for path in paths]
        fingerprints = [sample.get("model_sha256") for sample in measurements]
        if not all(fingerprints):
            raise ValueError("两份导出模型都需要能在同一套运行时检查中加载")
        if fingerprints[0] == fingerprints[1]:
            raise ValueError("选定的两份运行时模型相同")
        layout = root / SOURCE / "layout_manifest.json"
        old_canvas = LayoutManifest.model_validate_json(
            (previous / SOURCE / layout.name).read_bytes()
        ).canvas
        if old_canvas != LayoutManifest.model_validate_json(layout.read_bytes()).canvas:
            raise ValueError("两个版本的原画画布尺寸不同，无法按同一构图比较")
        target = "qa/reported-head-comparison.png"
        with TemporaryDirectory(dir=root / "qa") as temp:
            frame = Path(temp) / "comparison.png"
            if not render_comparison(*paths, layout, frame, profile):
                raise ValueError("分层中缺少可定位的脸部")
            frame.replace(root / target)
        record = "qa/reported-head-comparison.json"
        write_json(
            root / record,
            {
                "baseline_model_sha256": fingerprints[0],
                "current_model_sha256": fingerprints[1],
                "baseline_revision": baseline.get("revision"),
                "motion_profile": profile,
                "baseline_head_geometry": measurements[0],
                "current_head_geometry": measurements[1],
            },
        )
        current["artifacts"].update({"选定基准头部对照": target, "头部对照模型指纹": record})
        write_json(root / "job.json", current)
        write_delivery(root, current)
        return root / target
