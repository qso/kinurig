"""Regenerate pose, isolation and tracer evidence using the exported renderer, including old projects."""

import base64
import hashlib
import io
import json
import shutil
import tempfile
import threading
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

from ..models.schemas import LayoutManifest
from .eye_spacing import runtime_folder
from .visual_qa import qa_font


@contextmanager
def _renderer(web):
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    from ..wallpaper.web_composer import wallpaper_templates

    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as api:
        folder = Path(tmp)
        config = json.loads((web / "wallpaper_config.json").read_text())
        model = (web / config["modelPath"]).resolve()
        if not model.is_relative_to(web.resolve()):
            raise ValueError("运行时模型路径超出壁纸包")
        for name, file in [
            ("character.p2lrt", model),
            ("p2l.js", web / "p2l.js"),
            ("p2l_runtime.wasm", web / "p2l_runtime.wasm"),
            ("probe.js", Path(__file__).with_name("review_runtime.js")),
            ("performance.js", Path(__file__).with_name("performance.js")),
            ("framing.js", wallpaper_templates() / "framing.js"),
        ]:
            shutil.copyfile(file, folder / name)
        (folder / "index.html").write_text('<body style="margin:0"><canvas></canvas></body>')
        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=tmp))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            args = ["--enable-unsafe-swiftshader"]
            try:
                browser = api.chromium.launch(channel="chrome", args=args)
            except PlaywrightError:
                browser = api.chromium.launch(args=args)
            with browser:
                page = browser.new_page(device_scale_factor=1)
                page.goto(f"http://127.0.0.1:{server.server_port}/")
                page.evaluate("async () => (await import('/probe.js')).load()")
                page.evaluate(
                    "frame => { window.performanceFrame = frame; }", config.get("performanceFrame")
                )
                yield page, hashlib.sha256(model.read_bytes()).hexdigest()
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


def _focus(layout, ids, margin):
    entries = [e.rect for e in layout.layers if e.id in ids]
    if not entries:
        return None
    left, top = min(r.left for r in entries), min(r.top for r in entries)
    right, bottom = max(r.left + r.width for r in entries), max(r.top + r.height for r in entries)
    gap = max(right - left, bottom - top) * margin
    return (left - gap, top - gap, right + gap, bottom + gap)


def _chart(frames, file):
    cols = len(frames[0][1])
    width, height = 352, 320
    out = Image.new("RGB", (width * cols, (height + 32) * len(frames)), (26, 30, 38))
    draw = ImageDraw.Draw(out)
    font = qa_font(14)
    for i, (label, images) in enumerate(frames):
        for j, (caption, im) in enumerate(images):
            tile = im.copy()
            tile.thumbnail((width - 6, height), Image.Resampling.LANCZOS)
            x = j * width + (width - tile.width) // 2
            y = i * (height + 32) + 32 + (height - tile.height) // 2
            out.paste(tile, (x, y), tile.getchannel("A"))
            draw.text(
                (j * width + 10, i * (height + 32) + 6),
                label + "  /  " + caption,
                fill="white",
                font=font,
            )
    out.save(file)


def _record(root, tracer):
    source = root / "01_editable_sources"
    layout = LayoutManifest.model_validate_json((source / "layout_manifest.json").read_bytes())
    web = runtime_folder(root)
    conf = json.loads((web / "wallpaper_config.json").read_text())
    controls = conf.get("partControls", [])
    eyes = [e.id for e in layout.layers if "eye" in e.tags and "white" in e.tags]
    eye_box = _focus(layout, eyes, 0.38)
    ornaments = [c for c in controls if c["group"] in ("衣饰", "头饰")]
    moving = max(
        ornaments or controls,
        key=lambda c: c.get("profile") in ("ribbon", "rear", "long"),
        default=None,
    )

    def poses(axis, values):
        return [(f"{axis} {v:+d}", {axis: v}) for v in values]

    tests = {
        "motion": (None, poses("ParamAngleX", [-18, 0, 18])),
        "eyes": (
            eye_box,
            [("Left", {"ParamEyeBallX": -1}), ("Front", {}), ("Right", {"ParamEyeBallX": 1})],
        ),
        "pitch": (eye_box, poses("ParamAngleY", [-12, 0, 12])),
    }
    if moving:
        box = _focus(layout, [moving["layer"]], 0.7)
        tests["isolated"] = (box, poses(moving["parameter"], [-1, 0, 1]))
    if ornaments:
        c = next((c for c in ornaments if c.get("profile") == "ribbon"), ornaments[0])
        tests["ornament"] = (_focus(layout, [c["layer"]], 0.65), poses(c["parameter"], [-1, 0, 1]))
    with _renderer(web) as (page, digest):
        dye = page.evaluate("measureDye()") if tracer else {}
        captures = {}
        for key, (box, settings) in tests.items():
            captures[key] = []
            for caption, params in settings:
                raw = page.evaluate("values => capturePose(values)", params)
                frame = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGBA")
                if box:
                    sx, sy = frame.width / layout.canvas.width, frame.height / layout.canvas.height
                    frame = frame.crop(
                        (
                            round(box[0] * sx),
                            round(box[1] * sy),
                            round(box[2] * sx),
                            round(box[3] * sy),
                        )
                    )
                captures[key].append((caption, frame))
    return captures, dye, {"model_sha256": digest, "poses": {k: v[1] for k, v in tests.items()}}


KEYS = {
    "motion": "动作修改对照",
    "eyes": "眼部近景对照",
    "pitch": "上下眼距对照",
    "ornament": "衣饰重影对照",
    "isolated": "部件单动实拍",
}


def render_review(root, limit, *, previous=None, tracer=True):
    out = root / "qa"
    out.mkdir(exist_ok=True)
    current, dye, desc = _record(root, tracer)
    old, old_desc = {}, None
    if previous:
        old, _, old_desc = _record(previous, False)
        if old_desc["model_sha256"] == desc["model_sha256"]:
            raise ValueError("基准与当前模型相同，无法生成版本对照")
    artifacts = {}
    captions = {}
    for key, images in current.items():
        rows = [("Current", images)]
        compare = key in old and desc["poses"][key] == old_desc["poses"][key]
        if compare:
            rows.insert(0, ("Previous", old[key]))
        name = "review-" + key + ".png"
        _chart(rows, out / name)
        artifacts[KEYS[key]] = "qa/" + name
        captions[KEYS[key]] = (
            "上行为旧版，下行为当前版，同一组参数。" if compare else "当前模型的三个实测姿态。"
        )
    if tracer:
        tests = dye["samples"]
        visible = all(row["magenta"] > limit for row in tests if row["open"])
        closed = max(row["magenta"] for row in tests if not row["open"])
        dye.update(
            status=("not_measured" if not visible else "pass" if closed <= limit else "review"),
            positive_controls_visible=visible,
            max_closed_pixels=closed,
            threshold=limit,
            method="Exported WebGL shader colours target meshes magenta and all others black; native alpha, occlusion and masks. Count R/B>=128 and G<32 at yaw -30/0/+30, closed and open.",
        )
    else:
        dye = {"status": "disabled"}
    details = {
        "current": desc,
        "previous": old_desc,
        "magenta_leak_test": dye,
        "captions": captions,
    }
    (out / "runtime-review.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2) + "\n"
    )
    return details, artifacts


def compare_action(root, previous, clip_name, seconds):
    """Render the same clip and frame in two exported runtimes and record both identities."""
    import math
    import re

    from ..pipeline import write_json

    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("取帧时间须为非负数")
    panels, sources = [], []
    for label, folder in (("Previous", previous), ("Current", root)):
        web = folder if (folder / "wallpaper_config.json").is_file() else runtime_folder(folder)
        with _renderer(web) as (page, sha):
            catalog = page.evaluate("performanceCatalog()")
            name = clip_name.casefold()
            clip = next(
                (c for c in catalog if name in {c["id"].casefold(), c["name"].casefold()}), None
            )
            if not clip or seconds > clip["seconds"]:
                raise ValueError(f"{label} 无动作 {clip_name!r} 或取帧时间超出动作长度")
            raw = page.evaluate(
                "s => performancePicture(s)", {"clip": clip["id"], "seconds": seconds}
            )
            im = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGBA")
        panels.append((label, im))
        sources.append({"label": label, "sha256": sha, "clip_id": clip["id"]})
    if sources[0]["sha256"] == sources[1]["sha256"]:
        raise ValueError("两项比较使用同一个运行时文件")
    slug = re.sub(r"[^a-z0-9_-]+", "-", clip_name.lower()).strip("-")[:45]
    if not slug:
        slug = hashlib.sha256(clip_name.encode()).hexdigest()[:12]
    path = root / "qa" / f"review-action-comparison-{slug}.png"
    rows = [(f"{clip_name} {seconds:g}s", panels)]
    shot = clip["name"].lower()
    boxes = [pic.getchannel("A").getbbox() for _, pic in panels]
    same_canvas = panels[0][1].size == panels[1][1].size
    ownership = root / "01_editable_sources/drapery-ownership.json"
    fabric_windows = {}
    fabric_coverage = {}
    if same_canvas and ownership.is_file():
        changes = json.loads(ownership.read_bytes())
        canvas = json.loads((ownership.parent / "layout_manifest.json").read_bytes())["canvas"]
        sw, sh = canvas["width"], canvas["height"]
        for transfer in changes.get("transfers", ()):
            if transfer["fragment"] not in changes.get("removed_layer_ids", ()):
                continue
            box = changes["changed_layers"][transfer["fragment"]]["changed_source_bounds"]
            carrier = transfer["carrier"]
            l, t, r, b = fabric_windows.get(carrier, box)
            fabric_windows[carrier] = [
                min(l, box[0]),
                min(t, box[1]),
                max(r, box[2]),
                max(b, box[3]),
            ]
        for carrier, (l, t, r, b) in fabric_windows.items():
            w, h = panels[0][1].size
            pad = max(8, round(max(r - l, b - t) * 0.25))
            region = (
                round(max(0, l - pad) * w / sw),
                round(max(0, t - pad) * h / sh),
                round(min(sw, r + pad) * w / sw),
                round(min(sh, b + pad) * h / sh),
            )
            crops = [(name, pic.crop(region)) for name, pic in panels]
            rows.append(("原位花纹 · " + carrier, crops))
            previous_alpha, current_alpha = [
                image.getchannel("A").point(lambda value: 255 if value >= 32 else 0)
                for _, image in crops
            ]
            fabric_coverage[carrier] = {
                "rendered_region_px": list(region),
                "alpha_threshold": 32,
                "previous_visible_px": previous_alpha.histogram()[255],
                "current_visible_px": current_alpha.histogram()[255],
                "changed_to_clear_px": ImageChops.subtract(
                    previous_alpha, current_alpha
                ).histogram()[255],
                "changed_to_visible_px": ImageChops.subtract(
                    current_alpha, previous_alpha
                ).histogram()[255],
            }
    if same_canvas and all(boxes) and shot in {"cheer", "wave", "legkick"}:
        left, top = min(b[0] for b in boxes), min(b[1] for b in boxes)
        right, bottom = max(b[2] for b in boxes), max(b[3] for b in boxes)
        h = bottom - top
        if shot == "legkick":
            detail = (left, round(top + 0.56 * h), right, bottom)
            label = "Legs and feet"
        else:
            detail = (left, top, right, round(top + 0.39 * h))
            label = "Shoulders"
        rows.append((label, [(name, pic.crop(detail)) for name, pic in panels]))
    _chart(rows, path)
    write_json(
        path.with_suffix(".json"),
        {
            "clip": clip_name,
            "time_seconds": seconds,
            "sources": sources,
            "ownership_windows_source_px": fabric_windows,
            "ownership_window_coverage": fabric_coverage,
        },
    )
    return path
