"""Straight-alpha RGB composition and verification of the delivered video loop."""

from __future__ import annotations

import asyncio
import json
import math
import re
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from .scenes import DEFAULT_COLOR

H264_BT709 = "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1"


def run_media(args, timeout=1800):
    process = subprocess.run(args, capture_output=True, timeout=timeout, check=False)
    if process.returncode:
        raise RuntimeError(f"{args[0]} 失败: {process.stderr.decode(errors='replace')[-1600:]}")
    return process.stdout


def video_info(path):
    payload = json.loads(
        run_media(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,duration,avg_frame_rate,nb_frames,pix_fmt,color_space,color_transfer,color_primaries:format=duration",
                "-of",
                "json",
                str(path),
            ],
            timeout=30,
        )
    )
    stream = payload["streams"][0]
    duration = float(stream.get("duration") or payload["format"]["duration"])
    return {
        "width": stream["width"],
        "height": stream["height"],
        "fps": float(Fraction(stream["avg_frame_rate"])),
        "duration": duration,
        "frames": int(stream["nb_frames"]) if stream.get("nb_frames", "").isdigit() else None,
        "pixel_format": stream["pix_fmt"],
        "color_space": stream.get("color_space"),
        "transfer": stream.get("color_transfer"),
        "primaries": stream.get("color_primaries"),
    }


def render_alpha_master(cli, project, destination, options, duration):
    """Render the native baked timeline and encode the ProRes stream directly to disk."""
    fps = float(options["fps"])
    count = round(duration * fps)
    if count <= 0:
        raise ValueError("循环视频至少需要一帧")
    # Large 4444 masters can exceed the Java array limit of the compiler's MOV
    # target. Its PNG sequence target uses the same native renderer, one file per frame.
    with tempfile.TemporaryDirectory(prefix=".raster-", dir=destination) as tmp:
        frames = Path(tmp)
        cli.export_target(project, "png-sequence", frames, name="frame", options=options)
        report = json.loads((frames / "frame.png-sequence.report.json").read_bytes())
        expected = [f"frame_{i:04d}.png" for i in range(count)]
        actual = set(report["files"])
        if not set(expected).issubset(actual) or actual.difference(
            expected, {f"frame_{count:04d}.png"}
        ):
            raise ValueError("原生渲染帧数与待机动作时长不一致")
        movie = frames / "character.mov"
        run_media(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-framerate",
                str(fps),
                "-start_number",
                "0",
                "-i",
                str(frames / "frame_%04d.png"),
                "-frames:v",
                str(count),
                "-vf",
                # Set frame metadata after RGB conversion as well as the encoder
                # and stream flags. Otherwise a PNG with unspecified primaries
                # makes the QuickTime colr atom override the ProRes frame tags.
                (
                    "scale=out_color_matrix=bt709:out_range=tv,format=yuva444p10le,"
                    "setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709"
                ),
                "-c:v",
                "prores_ks",
                "-profile:v",
                "4444",
                "-pix_fmt",
                "yuva444p10le",
                "-alpha_bits",
                "16",
                "-threads",
                "6",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-bsf:v",
                "prores_metadata=color_primaries=bt709:color_trc=bt709:colorspace=bt709",
                "-movflags",
                "+write_colr",
                str(movie),
            ]
        )
        info = video_info(movie)
        if (
            info["frames"] != count
            or abs(info["fps"] - fps) > 0.001
            or "a" not in info["pixel_format"]
            or any(info[key] != "bt709" for key in ("color_space", "transfer", "primaries"))
        ):
            raise ValueError(
                f"透明母带规格异常，预期 {count} 帧、{fps:g} fps、Alpha 和 BT.709；实测 {info}"
            )
        movie.replace(destination / movie.name)
        destination.joinpath("character.mov.report.json").write_text(
            json.dumps(
                {
                    "target": "mov",
                    "compiler": report.get("compiler"),
                    "raster_target": "png-sequence",
                    "files": [movie.name],
                    "losses": report["losses"],
                    "video": info,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )


def compose_video_wallpaper_local(
    character_alpha_mov,
    scene_layers,
    out_mp4,
    width=1920,
    height=1080,
    fps=30,
    bgm_audio=None,
    duration_seconds=None,
    base_color=DEFAULT_COLOR,
):
    if not re.fullmatch("#[0-9a-fA-F]{6}", base_color):
        raise ValueError("视频底色必须为 #RRGGBB")
    if duration_seconds is None:
        duration_seconds = video_info(character_alpha_mov)["duration"]
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("视频时长无效")
    args = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-filter_complex_threads",
        "3",
        "-i",
        str(character_alpha_mov),
    ]
    graph = [f"color=c=0x{base_color[1:]}:s={width}x{height}:r={fps},format=rgba[base]"]
    for layer in scene_layers:
        args += (
            ["-stream_loop", "-1"]
            if layer.kind == "loop_video"
            else ["-loop", "1", "-framerate", str(fps)]
        ) + ["-i", str(layer.path)]
    planes = sorted(
        [(layer.depth, i + 1) for i, layer in enumerate(scene_layers)] + [(0, 0)],
        key=lambda x: (x[0], x[1] == 0),
    )
    previous = "base"
    for idx, (_, stream) in enumerate(planes):
        clock = ""
        if stream:
            layer = scene_layers[stream - 1]
            if layer.kind == "loop_video":
                length = video_info(layer.path)["duration"]
                repeats = max(1, round(duration_seconds / length))
                clock = f"setpts=(PTS-STARTPTS)*{duration_seconds / (length * repeats):.12g},"
            if len(scene_layers) > 1 and layer.parallax_strength:
                # A periodic camera drift returns every scene plane to its starting registration.
                margin_x, margin_y = max(2, round(width * 0.04)), max(2, round(height * 0.04))
                amp_x = min(margin_x, layer.parallax_strength * width / 1920)
                amp_y = min(margin_y, layer.parallax_strength * height / 1080 * 0.4)
                # Ease the camera through the registered start pose, with zero wrap velocity.
                # Both harmonics are periodic and their difference still travels to either side.
                phase = f"(2*PI*t/{duration_seconds:.8f})"
                drift = f"((sin({phase})-0.5*sin(2*{phase}))/1.299038106)"
                # Odd scaled sizes leave the center on a half-pixel. Round the static
                # center separately so opposite subpixel offsets at the seam keep registration.
                x = f"floor((iw-ow)/2)+round({amp_x:.5f}*{drift})"
                y = f"floor((ih-oh)/2)+round({amp_y:.5f}*{drift})"
                scale = f"scale={width + 2 * margin_x}:{height + 2 * margin_y}:force_original_aspect_ratio=increase,crop={width}:{height}:{x}:{y}"
            else:
                scale = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}"
        else:
            scale = f"scale={width}:{height}:force_original_aspect_ratio=decrease"
        graph.append(f"[{stream}:v]{clock}fps={fps},{scale},setsar=1,format=rgba[plane{idx}]")
        graph.append(
            f"[{previous}][plane{idx}]overlay=(W-w)/2:(H-h)/2:format=rgb:alpha=straight:shortest=1[v{idx}]"
        )
        previous = f"v{idx}"
    graph.append(f"[{previous}]scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[encoded]")
    if bgm_audio:
        args += ["-stream_loop", "-1", "-i", str(bgm_audio)]
    args += ["-filter_complex", ";".join(graph), "-map", "[encoded]"]
    if bgm_audio:
        args += ["-map", f"{len(scene_layers) + 1}:a:0", "-c:a", "aac", "-b:a", "192k"]
    # The endpoint belongs to the next repetition. Fractional input frame times must not add it twice.
    args += ["-t", str(duration_seconds), "-frames:v", str(round(duration_seconds * fps))]
    args += [
        "-c:v",
        "libx264",
        "-threads",
        "6",
        "-crf",
        "13" if width <= 1920 else "15",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
        "-bsf:v",
        H264_BT709,
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    run_media(args)
    return out_mp4


def seam_difference(path):
    """Mean RGB difference (0..255) on 5 adjacent pairs and the wrap, at quarter HD."""
    cap = cv2.VideoCapture(str(path))
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 3:
            raise ValueError("视频太短，无法测量循环接缝")
        # Sample the two frames on each side and spaced interior adjacent pairs.
        left = sorted(set([0, count - 2] + [round((count - 2) * q) for q in (0.25, 0.5, 0.75)]))
        samples = {}
        for i in left:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            for index in (i, i + 1):
                ok, raw = cap.read()
                if not ok:
                    raise ValueError(f"无法解码第 {index} 帧")
                samples[index] = cv2.resize(raw, (480, 270), interpolation=cv2.INTER_AREA).astype(
                    np.int16
                )

        def delta(a, b):
            difference = np.abs(samples[a] - samples[b])
            return float(difference.mean()), float(np.percentile(difference.max(axis=2), 99))

        edges = [delta(i, i + 1) for i in left]
        mean, local = delta(count - 1, 0)
        # The 75th percentile excludes one bad endpoint pair from its own threshold.
        # Absolute floors allow minor I-frame compression changes in very still clips.
        mean_limit = max(2.0, 3 * float(np.percentile([x[0] for x in edges], 75)) + 0.25)
        local_limit = max(14.0, 3 * float(np.percentile([x[1] for x in edges], 75)) + 3)
        return {
            "status": "review" if mean > mean_limit or local > local_limit else "pass",
            "wrap_mean_rgb_delta": round(mean, 4),
            "adjacent_mean_rgb_deltas": [round(x[0], 4) for x in edges],
            "wrap_p99_max_channel": round(local, 4),
            "adjacent_p99_max_channel": [round(x[1], 4) for x in edges],
            "mean_delta_review_above": round(mean_limit, 4),
            "p99_delta_review_above": round(local_limit, 4),
            "sample_size": [480, 270],
        }
    finally:
        cap.release()


def verify_video(path, width, height, fps, period):
    result = video_info(path)
    if (result["width"], result["height"]) != (width, height) or abs(fps - result["fps"]) > 0.02:
        raise ValueError(
            f"视频输出规格不符：{result['width']}x{result['height']} @ {result['fps']}"
        )
    if result["frames"] is not None and result["frames"] != round(period * fps):
        raise ValueError(f"循环目标 {round(period * fps)} 帧，实际 {result['frames']}")
    if abs(result["duration"] - period) > 0.55 / fps + 1e-4:
        raise ValueError(f"循环视频时长 {result['duration']:.3f}s，动作周期 {period:.3f}s")
    if any(result[key] != "bt709" for key in ("color_space", "transfer", "primaries")):
        raise ValueError("缺少 BT.709 色彩标记")
    result["seam"] = seam_difference(path)
    return result


async def deliver_video(cfg, mov, scenes, folder, duration, color, bgm_audio=None):

    fps, engine = cfg.routing.video_target_fps, cfg.routing.video_upscale_engine
    preview = folder / "preview.mp4"
    output = folder / f"wallpaper_4k{fps}_loop.mp4"
    preview_fps = min(30, fps)
    await asyncio.to_thread(
        compose_video_wallpaper_local,
        mov,
        scenes,
        preview,
        fps=preview_fps,
        duration_seconds=duration,
        base_color=color,
        bgm_audio=bgm_audio,
    )
    if engine == "none":
        await asyncio.to_thread(
            compose_video_wallpaper_local,
            mov,
            scenes,
            output,
            width=3840,
            height=2160,
            fps=fps,
            duration_seconds=duration,
            base_color=color,
            bgm_audio=bgm_audio,
        )
        method = "PSD2Live native timeline / FFmpeg RGB composite"
    else:
        raise ValueError("Only local rendering is supported")
    report = {
        "method": method,
        "scene_layers": [
            {"name": plane.name, "depth": plane.depth, "kind": plane.kind} for plane in scenes
        ],
        "master": {**video_info(mov), "seam": await asyncio.to_thread(seam_difference, mov)},
        "period_seconds": duration,
        "warmup_seconds": duration,
        "requested_bake_tail_seconds": cfg.rigging.physics_bake_tail_seconds,
        "preview": await asyncio.to_thread(
            verify_video, preview, 1920, 1080, preview_fps, duration
        ),
        "final": await asyncio.to_thread(verify_video, output, 3840, 2160, fps, duration),
    }
    (folder / "video-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    return output
