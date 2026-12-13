"""Bake one warm, closed period through the external PSD2Live motion API."""

from __future__ import annotations

import asyncio
import bisect
import json

from ..rigging.idle import CLIP_NAME
from ..rigging.psd2live_mcp import Psd2LiveMcpSession


def shift_key(key, offset):
    shifted = dict(key, time=key["time"] + offset)
    # Cubism Bézier control points carry absolute time,value pairs.
    for handle in ("in", "out"):
        if key.get(handle):
            shifted[handle] = [key[handle][0] + offset, key[handle][1]]
    return shifted


def repeated_clip(clip):
    period = clip["duration"]
    if not period > 0:
        raise ValueError("待机动作时长无效")
    curves = []
    for curve in clip["curves"]:
        keys = curve["keys"]
        repeated = keys + [shift_key(k, period) for k in keys if k["time"] > 0]
        curves.append(dict(curve, keys=repeated))
    return dict(
        clip, id="wallpaper_warmup", name="Wallpaper Warmup", duration=2 * period, curves=curves
    )


def curve_value(keys, t):
    times = [k["time"] for k in keys]
    i = bisect.bisect_left(times, t)
    if i == len(keys):
        return keys[-1]["value"]
    if i == 0 or abs(times[i] - t) < 1e-6:
        return keys[i]["value"]
    a, b = keys[i - 1], keys[i]
    return a["value"] + (b["value"] - a["value"]) * (t - a["time"]) / (b["time"] - a["time"])


def cut_period(clip, period):
    curves = []
    for curve in clip["curves"]:
        keys = curve["keys"]
        if not keys:
            continue
        inside = [
            shift_key(k, -period) for k in keys if period + 1e-6 < k["time"] < 2 * period - 1e-6
        ]
        curves.append(
            dict(
                curve,
                keys=[
                    {"time": 0.0, "value": curve_value(keys, period)},
                    *inside,
                    {"time": period, "value": curve_value(keys, 2 * period)},
                ],
            )
        )
    return dict(
        clip, id="wallpaper_loop", name="Wallpaper Loop", duration=period, loop=True, curves=curves
    )


async def prepare_baked_loop(cli, cfg, project, tmp):
    clips = json.loads(await asyncio.to_thread(cli.invoke, "animation", "list", project))["clips"]
    source = next((c for c in clips if c["name"] == CLIP_NAME), None) or next(
        (c for c in clips if c["name"] == "Idle"), None
    )
    if source is None:
        raise ValueError("找不到可循环播放的待机动作")
    warm_model, baked_model, result = (tmp / f"{s}.psd2live" for s in ("warmup", "baked", "loop"))
    async with Psd2LiveMcpSession(cfg, tmp / "loop-store") as session:
        await session.write("project", {"path": str(project.resolve())}, op="open")
        data, _ = await session.call("motion", {"id": source["id"]}, op="get")
        source_clip = data["clip"]
        warm = repeated_clip(source_clip)
        await session.write("motion", {"clip": warm}, op="put")
        await session.write("project", {"path": str(warm_model.resolve())}, op="save_as")
        await asyncio.to_thread(cli.bake_idle_physics, warm_model, baked_model, warm["name"])
        clips = json.loads(await asyncio.to_thread(cli.invoke, "animation", "list", baked_model))[
            "clips"
        ]
        baked = next(c for c in clips if c["name"] == warm["name"] + " Physics")
        await session.write("project", {"path": str(baked_model.resolve())}, op="open")
        data, _ = await session.call("motion", {"id": baked["id"]}, op="get")
        clip = cut_period(data["clip"], source_clip["duration"])
        await session.write("motion", {"clip": clip}, op="put")
        await session.write("motion", {"id": clip["id"]}, op="close_loop")
        await session.write("project", {"path": str(result.resolve())}, op="save_as")
    return result, clip["id"], source_clip["duration"]
