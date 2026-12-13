"""Measure gaze, parallax, hit reactions, speech and limb isolation on the shipped Chromium page."""

import argparse
import hashlib
import json
import math
import threading
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

from .wallpaper_gestures import measure_gestures


@contextmanager
def _server(folder):
    # DevTools evicts large response bodies under pressure. Hash the bytes the
    # local HTTP server actually sends and pair each receipt with a finished
    # browser response. Keep only the small config body for interpreting results.
    receipts = {}
    complete = threading.Condition()

    class Assets(SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def copyfile(self, source, outputfile):
            name = unquote(urlsplit(self.path).path.lstrip("/"))
            config = name == "wallpaper_config.json"
            if not config and Path(name).suffix.lower() not in {
                ".p2lrt",
                ".js",
                ".css",
                ".wasm",
                ".html",
            }:
                return super().copyfile(source, outputfile)
            digest = hashlib.sha256()
            length = 0
            body = bytearray() if config else None
            while chunk := source.read(256 * 1024):
                outputfile.write(chunk)
                digest.update(chunk)
                length += len(chunk)
                if body is not None:
                    body.extend(chunk)
            outputfile.flush()
            with complete:
                receipts.setdefault(name, {})[digest.hexdigest()] = (length, body)
                complete.notify_all()

    def receipt(name, response):
        if response is None or not response.ok or response.finished() is not None:
            raise ValueError(f"浏览器未成功接收 {name}")
        with complete:
            if not complete.wait_for(lambda: name in receipts, timeout=5):
                raise ValueError(f"未取得 {name} 的完整 HTTP 传输记录")
            if len(receipts[name]) != 1:
                raise ValueError(f"验收期间 {name} 返回了不同版本，请重跑")
            digest, (length, body) = next(iter(receipts[name].items()))
        content_length = response.headers.get("content-length")
        if content_length is None or int(content_length) != length:
            raise ValueError(f"{name} 的 HTTP 长度与实际发送字节数不符")
        return digest, length, body

    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Assets, directory=str(folder))) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", receipt
        finally:
            server.shutdown()
            thread.join()


def _advance(page, seconds):
    target = page.evaluate("wallpaperObservation.time") + seconds
    page.wait_for_function("t => wallpaperObservation.time >= t", arg=target, timeout=20_000)


def _pointer(page, ranges):
    rect = page.locator("#character-canvas").bounding_box()
    x, y, w, h = rect["x"], rect["y"], rect["width"], rect["height"]
    points = {
        "left": (x + w * 0.04, y + h * 0.38),
        "right": (x + w * 0.96, y + h * 0.38),
        "up": (x + w * 0.5, y + h * 0.015),
        "down": (x + w * 0.5, y + h * 0.985),
    }
    samples = {}
    for label in ("left", "right", "left_again", "up", "down", "up_again"):
        point = points[label.removesuffix("_again")]
        page.mouse.move(*point)
        _advance(page, 0.72)
        samples[label] = page.evaluate("wallpaperObservation.snapshot()")
        samples[label]["mouse_css_px"] = list(point)

    axes = {}
    for axis, first, middle, last, sign in [
        ("ParamAngleX", "left", "right", "left_again", 1),
        ("ParamEyeBallX", "left", "right", "left_again", 1),
        ("ParamAngleY", "up", "down", "up_again", -1),
        ("ParamEyeBallY", "up", "down", "up_again", -1),
    ]:
        if axis not in ranges or ranges[axis][0] == ranges[axis][1]:
            continue
        a, b, c = [samples[key]["parameters"][axis] for key in (first, middle, last)]
        response = min((b - a) * sign, (b - c) * sign) / (ranges[axis][1] - ranges[axis][0])
        axes[axis] = {
            "range": ranges[axis],
            "values": [a, b, c],
            "bidirectional_range_fraction": response,
            "pass": response >= 0.06,
        }
    status = (
        ("pass" if all(a["pass"] for a in axes.values()) else "review")
        if axes
        else "not_applicable"
    )
    return {
        "status": status,
        "min_bidirectional_range_fraction": 0.06,
        "axes": axes,
        "samples": samples,
    }


def _parallax(samples, layers):
    if not layers:
        return {"status": "not_applicable", "planes": [], "relative_depth": "not_applicable"}
    positions = {loc: {p["path"]: p for p in sample["scene"]} for loc, sample in samples.items()}
    planes = []
    for layer in layers:
        path = str(layer.get("path", "")).removeprefix("./")
        pos = [
            positions[key].get(path)
            for key in ("left", "right", "left_again", "up", "down", "up_again")
        ]
        strength = layer.get("parallax_strength", 12)
        if not isinstance(strength, (float, int)) or not math.isfinite(strength):
            strength = 12
        entry = {
            "path": path,
            "name": layer.get("name", ""),
            "depth": layer.get("depth"),
            "strength": strength,
        }
        if not all(p and p["loaded"] for p in pos):
            entry.update(loaded=False, **{"pass": False})
        else:
            a, b, c, d, e, f = pos
            shifts = [b["x"] - a["x"], b["x"] - c["x"], e["y"] - d["y"], e["y"] - f["y"]]
            # Positive strengths move opposite the cursor. Account for very subtle authored layers.
            sign = -1 if strength >= 0 else 1
            moved = all(sign * v >= min(0.5, abs(strength) * 0.2) for v in shifts)
            entry.update(
                loaded=True,
                right_minus_left_css_px=shifts[0],
                down_minus_up_css_px=shifts[2],
                **{"pass": moved if strength else max(map(abs, shifts)) < 0.25},
            )
        planes.append(entry)
    pairs = []
    for i, a in enumerate(planes):
        for b in planes[i + 1 :]:
            if (
                not (a["loaded"] and b["loaded"])
                or a["depth"] == b["depth"]
                or a["strength"] == b["strength"]
            ):
                continue
            diff = abs(a["right_minus_left_css_px"] - b["right_minus_left_css_px"])
            pairs.append({"paths": [a["path"], b["path"]], "relative_travel_css_px": diff})
    relative = "not_applicable"
    if pairs:
        relative = "pass" if all(p["relative_travel_css_px"] > 0.2 for p in pairs) else "review"
    if len(planes) > 1 and len({p["depth"] for p in planes}) > 1 and not pairs:
        relative = "review" if any(p["strength"] for p in planes) else "not_applicable"
    good = all(p["pass"] for p in planes) and relative != "review"
    return {
        "status": "pass" if good else "review",
        "planes": planes,
        "pairs": pairs,
        "relative_depth": relative,
    }


def _click(page, area, meta, modern):
    target = area["id"] if area else None
    page.evaluate("wallpaperObservation.click = null")
    for _ in range(2):
        point = page.evaluate("id=>wallpaperObservation.hitPoint(id)", target)
        if not point:
            return {
                "status": "review" if area else "not_applicable",
                "requested": target,
                "reason": "当前画面找不到可点击区域",
            }
        page.mouse.move(*point)
        _advance(page, 0.20)
        current = page.evaluate("id=>wallpaperObservation.hitPoint(id)", target)
        if not current:
            continue
        page.mouse.click(*current)
        if page.evaluate("wallpaperObservation.click?.actual_area") == target:
            break
    click = page.evaluate("wallpaperObservation.click")
    if not click or click["actual_area"] != target:
        return {
            "status": "review",
            "requested": target,
            "reason": "鼠标实际点击位置没有命中指定区域",
        }
    page.wait_for_function(
        """()=>{const c=wallpaperObservation.click;
          if (!c || c.elapsed<.9) return false;
          const active=Object.keys(c.overlays);
          const duration=Math.max(2,...wallpaperObservation.meta().clips.filter(v=>active.includes(v.id)).map(v=>v.seconds || 0));
          return c.released || c.elapsed>Math.min(duration+3,24);}""",
        timeout=60_000,
    )
    result = page.evaluate("wallpaperObservation.click")
    page.evaluate("wallpaperObservation.click = null")
    overlays = result["overlays"]
    reactions = result["expressions"]
    texture = {}
    for mesh in meta["texture_meshes"]:
        parameter = mesh["parameter"]
        if parameter in reactions or result["param_peaks"].get(parameter, 0) > 0.25:
            texture[mesh["name"]] = {
                "parameter": parameter,
                "peak": result["param_peaks"].get(parameter),
                "opacity_increase": result["opacity_increase"].get(mesh["id"], 0),
            }
    if area:
        motion = any(t > 0.05 for t in overlays.values())
        advanced = (
            result["base_continuous"]
            and result["base_under_overlay"]
            and result["base_advance_s"] > 0.15
        )
        head = any(s in (target + " " + area["name"]).lower() for s in ("head", "face", "头", "脸"))
        gestures = ("tilt", "shy", "nod") if head else ("wave", "cheer", "sway")
        looks = ("blush", "脸红", "頰紅") if head else ("star", "heart", "星", "爱心")
        has_gestures = any(
            any(s in (c["id"] + c["name"]).lower() for s in gestures) for c in meta["clips"]
        )
        has_art = any(
            any(s in m["parameter"].lower() for s in looks) for m in meta["texture_meshes"]
        )
        painted = bool(texture) and any(v["opacity_increase"] > 0.20 for v in texture.values())
        if not (has_gestures or meta["expressions"] or motion):
            status = "not_applicable"
        elif not (motion or reactions) and not modern:
            status = "not_supported"
        else:
            good = (motion or reactions) and (not has_gestures or (motion and advanced))
            good = good and (not has_art or painted) and result["released"]
            status = "pass" if good else "review"
    else:
        status = "pass" if not overlays and not reactions else "review"
    return {
        "status": status,
        "requested": target,
        "actual_area": result["actual_area"],
        "mouse_css_px": result["at"],
        "secondary_clip_peak_time_s": overlays,
        "native_expression_ids": reactions,
        "texture_art": texture,
        "base_clip": result["base_id"],
        "base_continued": result["base_continuous"],
        "base_during_overlay": result["base_under_overlay"],
        "base_advance_s": result["base_advance_s"],
        "returned_to_base": result["released"],
        "observed_seconds": result["elapsed"],
    }


def measure_wallpaper_interaction(web: Path) -> dict:
    web = Path(web)
    config_file = web / "wallpaper_config.json"
    if not config_file.is_file():
        return {"status": "not_applicable", "reason": "没有已发布的交互壁纸"}
    report = {
        "status": "review",
        "model_sha256": None,
        "viewport_css_px": [768, 800],
        "method": (
            "Chrome 加载成品 index.html，测鼠标跟随、命中反应、视差和按住互动。"
            "读取原生参数、动作轨、可见网格顶点、贴图透明度和场景元素的实际位移。"
        ),
    }
    try:
        config = json.loads(config_file.read_bytes())
    except (OSError, ValueError) as error:
        return {**report, "error": str(error)[:500]}
    network = {}
    errors = []
    with _server(web) as (origin, receipt), sync_playwright() as api:
        try:
            try:
                browser = api.chromium.launch(
                    channel="chrome", args=["--enable-unsafe-swiftshader"]
                )
            except PlaywrightError:
                browser = api.chromium.launch(args=["--enable-unsafe-swiftshader"])
            with browser:
                page = browser.new_page(
                    viewport={"width": 768, "height": 800}, device_scale_factor=1
                )
                page.on("pageerror", lambda error: errors.append(str(error)[:500]))
                page.on(
                    "response",
                    lambda response: network.update(
                        {unquote(urlsplit(response.url).path.lstrip("/")): response}
                    ),
                )
                page.goto(origin + "/index.html", wait_until="load", timeout=60_000)
                page.evaluate(Path(__file__).with_suffix(".js").read_text())
                page.wait_for_function(
                    "Boolean(window.wallpaperObservation?.player)", timeout=60_000
                )
                _, _, config_bytes = receipt(
                    "wallpaper_config.json", network.get("wallpaper_config.json")
                )
                config = json.loads(config_bytes)
                digests = {}
                lengths = {}
                for name in (
                    config["modelPath"].removeprefix("./"),
                    "index.html",
                    "wallpaper_config.json",
                    "wallpaper.js",
                    "p2l.js",
                    "p2l_runtime.wasm",
                    "performance.js",
                    "body-controls.js",
                    "controls.css",
                ):
                    response = network.get(name)
                    if response and response.ok:
                        digests[name], lengths[name], _ = receipt(name, response)
                report["served_sha256"] = digests
                report["served_bytes"] = lengths
                report["model_sha256"] = digests.get(config["modelPath"].removeprefix("./"))
                meta = page.evaluate("wallpaperObservation.meta()")
                report["motion_profile"] = config.get("motionProfile")
                report["available_features"] = meta["available_features"]
                report["pointer"] = _pointer(page, meta["ranges"])
                report["parallax"] = _parallax(
                    report["pointer"]["samples"], config.get("sceneLayers", [])
                )
                areas = meta["hit_areas"]
                selected = []
                for terms in (("head", "face", "头", "脸"), ("body", "torso", "身体", "躯干")):
                    selected.extend(
                        next(
                            (
                                [area]
                                for area in areas
                                if any(
                                    term in (area["id"] + " " + area["name"]).lower()
                                    for term in terms
                                )
                            ),
                            [],
                        )
                    )
                modern = "cursorTracking" in config
                report["clicks"] = [_click(page, area, meta, modern) for area in selected]
                report["blank_click"] = (
                    _click(page, None, meta, modern) if selected else {"status": "not_applicable"}
                )
                report["hit_areas"] = areas
                states = {c["status"] for c in report["clicks"]}
                report["click_status"] = next(
                    (s for s in ("review", "not_supported", "pass") if s in states),
                    "not_applicable",
                )
                report["direct_controls"] = measure_gestures(
                    page,
                    _advance,
                    packaged=(web / "body-controls.js").is_file(),
                    part_controls=config.get("partControls", []),
                )
                page.evaluate("wallpaperObservation.stop()")
            outcomes = [
                report["pointer"],
                report["parallax"],
                report["blank_click"],
                report["direct_controls"],
                *report["clicks"],
            ]
            report["status"] = (
                "pass"
                if report["model_sha256"]
                and not errors
                and all(item["status"] != "review" for item in outcomes)
                else "review"
            )
            if report["status"] == "pass" and not any(
                obs["status"] == "pass"
                for obs in [
                    report["pointer"],
                    report["parallax"],
                    report["direct_controls"],
                    *report["clicks"],
                ]
            ):
                report["status"] = "not_applicable"
        except (PlaywrightError, KeyError, ValueError, OSError) as error:
            report["error"] = str(error)[:800]
    report["page_errors"] = errors
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("web", type=Path)
    parser.add_argument("--output", type=Path, help="完成后原子保存完整 JSON 报告")
    args = parser.parse_args()
    result = measure_wallpaper_interaction(args.web)
    if args.output:
        from ..pipeline import write_json

        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, result)
        print(f"{result['status']} · {args.output}")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(2 if result["status"] == "review" else 0)
