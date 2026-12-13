"""Check actual SDK inputs before pairing two local turn recordings for review."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from ..pipeline import write_json
from .native_motion import _drive


def _take(path: Path) -> dict:
    row = json.loads(path.with_suffix(".json").read_bytes())
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["video_sha256"]:
        raise ValueError(f"录像与参数记录不匹配 {path.name}")
    if row["unsupported_inputs"]:
        raise ValueError(f"{path.name} 缺少输入 {row['unsupported_inputs']}")
    if (
        set(row["segments_s"]) != {"turn"}
        or row.get("synthetic_angle_mapping")
        or len(row["parameters"]) != 4 * row["physics_hz"]
    ):
        raise ValueError(f"请使用完整支持同组输入的 --turn-only 录像 {path.name}")
    return row


def pair_turns(left: Path, right: Path, output: Path) -> dict:
    if output.suffix != ".mp4" or output.resolve() in (left.resolve(), right.resolve()):
        raise ValueError("请选择独立的 MP4 输出路径")
    a, b = _take(left), _take(right)
    if any(a[k] != b[k] for k in ("view", "physics_hz", "fps", "segments_s")):
        raise ValueError("两段录像的取景、帧率或时间范围不一致")
    samples = list(zip(a["parameters"], b["parameters"], strict=True))
    deltas = {
        key: max(abs(x[key] - y[key]) for x, y in samples)
        for key in _drive(0)
        if not key.startswith(("ParamSkel", "ParamArm"))
    }
    if any(deltas.values()):
        raise ValueError(f"两侧实际输入有偏差，不能作为同输入对照 {deltas}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        tmp = Path(folder) / "pair.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                left,
                "-i",
                right,
                "-filter_complex",
                "[0:v]pad=iw+2:ih:0:0:color=0xbbc7cf[left];[left][1:v]hstack=inputs=2:shortest=1[v]",
                "-map",
                "[v]",
                "-c:v",
                "libx264",
                "-crf",
                "15",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                tmp,
            ],
            check=True,
        )
        info = {
            "left": left.stem,
            "right": right.stem,
            "sources": [a["sha256"], b["sha256"]],
            "videos": [a["video_sha256"], b["video_sha256"]],
            "sdk_hz": a["physics_hz"],
            "frames_per_second": a["fps"],
            "samples": len(samples),
            "max_absolute_parameter_differences": deltas,
            "sha256": hashlib.sha256(tmp.read_bytes()).hexdigest(),
        }
        tmp.replace(output)
        write_json(output.with_suffix(".json"), info)
        return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("left", "right", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(pair_turns(args.left, args.right, args.output)["max_absolute_parameter_differences"])
