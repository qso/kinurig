"""Attach three measured cursor traces to the Studio comparison for this model pair."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from ..pipeline import TARGETS, job_lock, read_job, write_delivery, write_json


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _timing(values):
    """Angles use a fixed rest axis, with the cursor returning to centre at frame 351."""

    def span(start, end):
        window = values[start:end]
        return round(max(window) - min(window), 3)

    return {
        "pitch_span_deg": span(0, 120),
        "orbit_span_deg": span(150, 330),
        "return_span_deg": span(351, 450),
        "positive_peak_frame": max(range(150, 330), key=values.__getitem__),
        "negative_peak_frame": min(range(150, 330), key=values.__getitem__),
    }


def _lateral_timing(values):
    def span(section):
        return round(max(section) - min(section), 4)

    active = values[:192]
    return {
        "active_pct": span(active),
        "release_pct": span(values[192:]),
        "positive_peak_frame": max(range(192), key=active.__getitem__),
        "negative_peak_frame": min(range(192), key=active.__getitem__),
    }


def _pitch_timing(values):
    def span(start):
        section = values[start : start + 180]
        return round(max(section) - min(section), 4)

    return {
        "slow_pct": span(0),
        "normal_pct": span(240),
        "fast_pct": span(480),
        "positive_peak_frame": max(range(240, 420), key=values.__getitem__),
        "negative_peak_frame": min(range(240, 420), key=values.__getitem__),
    }


def _source(path, model=None, *, sway=False, pitch_sweep=False):
    video = path.with_suffix(".mp4")
    meta = json.loads(path.with_suffix(".json").read_bytes())
    cursor = meta.get("cursor", {})
    sweep, window = ("sway", [0, 3.2]) if sway else ("orbit", [2.5, 5.5])
    if pitch_sweep:
        sweep, window = "pitch_sweep", [0, 12]
    if (
        meta.get("physics_hz") != 60
        or cursor.get("status") != "measured"
        or meta["segments_s"].get(sweep) != window
        or meta.get("solo")
        or meta.get("hide")
        or meta.get("focus_mesh")
        or _digest(video) != meta["video_sha256"]
    ):
        raise ValueError(f"缺少有效的跟随实拍或录像已改变 {path}")
    if model:
        model = model.resolve()
        from ..cubism_view.importer import _asset

        catalog = json.loads((model / "cubism-view.json").read_bytes())
        for key, suffix in [("moc", ".moc3"), ("physics", ".json")]:
            if catalog.get(key) and _digest(_asset(model, catalog[key], suffix)) != meta[
                "sha256"
            ].get(key):
                raise ValueError(f"模型或物理已更换，需要重新录制 {path}")
        if catalog.get("tracking", {}) != cursor.get("tracking") or bool(
            catalog.get("coordinatedMotion")
        ) != cursor.get("coordinated"):
            raise ValueError(f"追踪映射已变化 {path}")
    return meta


def attach_tracks(
    root, reference, current, previous, other, tracks, *, sway=False, tips=(), pitch_sweep=False
):
    """Pair reviewed mesh IDs rather than matching unrelated IDs across models."""
    if pitch_sweep and sway:
        raise ValueError("一次比较只能使用同一种轨迹")
    if pitch_sweep:
        field, stem, title, samples, measure = (
            "pitchTracks",
            "pitch",
            "纵向位移曲线",
            720,
            _pitch_timing,
        )
    elif sway:
        field, stem, title, samples, measure = (
            "swayTracks",
            "sway",
            "横向位移曲线",
            300,
            _lateral_timing,
        )
    else:
        field, stem, title, samples, measure = "angleTracks", "orbit", "垂饰摆角曲线", 450, _timing
    if set(tips) and (not sway or not set(tips) <= {t[0] for t in tracks}):
        raise ValueError("末端位移需要指定左右跟随曲线中的部件")
    if root.resolve() == reference.resolve():
        raise ValueError("请选择独立的参照模型")
    with job_lock(root), job_lock(reference):
        job, ref = read_job(root), read_job(reference)
        if ref.get("kind") != "imported_cubism" or not ref.get("source_fingerprint"):
            raise ValueError("请选择有文件指纹的商用参照项目")
        sources = [
            _source(current, root / "qa/native-view", sway=sway, pitch_sweep=pitch_sweep),
            _source(previous, sway=sway, pitch_sweep=pitch_sweep),
            _source(other, reference / TARGETS["web"], sway=sway, pitch_sweep=pitch_sweep),
        ]
        groups = []
        for label, *ids in tracks:
            rows = []
            for source, mesh in zip(sources, ids, strict=True):
                row = source["cursor"]["meshes"].get(mesh, {})
                if sway or pitch_sweep:
                    bands = row.get("bands", {})
                    values = bands.get("bottom", [])
                    if label not in tips:
                        values = [
                            round(b - a, 5)
                            for a, b in zip(bands.get("top", []), values, strict=True)
                        ]
                else:
                    values = row.get("angle_delta_deg", [])
                if len(values) != samples or not all(map(math.isfinite, values)):
                    raise ValueError(f"网格 {mesh} 缺少完整轨迹，请检查分层和录制版本")
                timing = measure(values)
                rows.append({"id": mesh, "values": values, "timing": timing})
            groups.append({"label": label, "tracks": rows, "tip": label in tips})
        info = {
            field: groups,
            "revision": job.get("revision"),
            "reference": {"id": ref["id"], "source_fingerprint": ref["source_fingerprint"]},
            "sources": [
                {"sha256": a["sha256"], "video_sha256": a["video_sha256"]} for a in sources
            ],
        }
        path = f"qa/{stem}-tracks.json"
        write_json(root / path, info)
        job["artifacts"][title] = path
        write_json(root / "job.json", job)
        write_delivery(root, job)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ["root", "reference", "current", "previous", "other"]:
        cli.add_argument(key, type=Path)
    cli.add_argument(
        "--track", nargs=4, metavar=("部件", "本版", "先前", "参照"), action="append", required=True
    )
    trajectories = cli.add_mutually_exclusive_group()
    trajectories.add_argument(
        "--pitch-sweep", action="store_true", help="比较三档上下跟随的纵向位移"
    )
    trajectories.add_argument("--sway", action="store_true", help="比较左右跟随时的横向位移")
    cli.add_argument("--tip", action="append", default=[], help="按下端画面位移比较的部件名")
    args = cli.parse_args()
    attach_tracks(
        args.root,
        args.reference,
        args.current,
        args.previous,
        args.other,
        args.track,
        sway=args.sway,
        tips=args.tip,
        pitch_sweep=args.pitch_sweep,
    )


if __name__ == "__main__":
    main()
