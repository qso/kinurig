"""Photograph two delivered Cubism models under the same native renderer and facial inputs."""

import hashlib
import io
import json
import mimetypes
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlparse

from PIL import Image, ImageChops, ImageDraw
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

from ..cubism_view.importer import VIEW_FILES, stage_exported_view
from ..cubism_view.runtime import ASSETS
from ..packaging.revisions import exchange_dirs
from ..pipeline import TARGETS, job_lock, read_job, write_delivery, write_json
from .drapery import measure_drapery
from .visual_qa import qa_font


def _native_folder(cfg, root, temporary):
    reference = root / TARGETS["web"]
    if (reference / "cubism-view.json").is_file():
        return reference
    return stage_exported_view(cfg, root, temporary)


def _landmark_surfaces(job):
    annotation = job / "qa/cubism-landmarks.json"
    if annotation.is_file():
        surfaces = json.loads(annotation.read_bytes())
        if not isinstance(surfaces, dict):
            raise ValueError("cubism-landmarks.json 需要提供眼窝、鼻与嘴部网格 ID")
        return surfaces
    return {
        "orbital_paint": ["ArtMeshEyewhiteR", "ArtMeshEyewhiteL"],
        "nose": "ArtMeshNose",
        "mouth": "ArtMeshMouthClose",
    }


def native_projection(page, catalog, landmarks, moc_sha, yaw, *, allow_partial=False):
    """Keep only normalized measurements from the annotated, fingerprinted MOC."""
    import numpy as np

    from ..rigging.turn_space import TurnSpace

    if landmarks.get("moc_sha256", moc_sha) != moc_sha:
        return {"status": "not_measured", "reason": "脸部标注与当前 MOC 指纹不符"}
    result = page.evaluate(
        Path(__file__).with_name("cubism_landmarks.js").read_text(),
        {
            "mocPath": catalog["moc"],
            "surfaces": landmarks,
            "yaw": yaw,
            "allowPartial": allow_partial and "moc_sha256" not in landmarks,
        },
    )
    sample = result.pop("grid", None)
    if not sample:
        return result
    if "unavailable" in sample:
        result["compound_unavailable"] = sample["unavailable"]
        return result
    l, r = landmarks["orbital_paint"]
    ids = {"eyeL": l, "eyeR": r}
    for target, role in (("nose", "nose"), ("lips", "mouth")):
        if landmarks[role] in sample["xy"]:
            ids[target] = landmarks[role]
    for key, values in sample["xy"].items():
        sample["xy"][key] = np.asarray(values).reshape(len(values), -1, 2)
    try:
        result["compound"] = TurnSpace(sample, ids).snapshot(yaw, result["pitch"])
    except ValueError as error:
        result["compound_unavailable"] = str(error)
    return result


def _capture(browser, source, *, yaw, enable_key, expression, landmarks=None):
    catalog = json.loads((source / "cubism-view.json").read_bytes())
    page = browser.new_page(viewport={"width": 620, "height": 670}, device_scale_factor=1)

    def serve(route):
        relative = unquote(urlparse(route.request.url).path).lstrip("/") or "index.html"
        base = ASSETS if relative in VIEW_FILES else source
        path = (base / relative).resolve()
        if not path.is_relative_to(base.resolve()) or not path.is_file():
            return route.fulfill(status=404)
        route.fulfill(
            path=path, content_type=mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        )

    def control(kind, **data):
        page.evaluate(
            "c=>window.postMessage(c,location.origin)",
            {"type": "cubism-control", "kind": kind, **data},
        )

    # Wait in renderer frames. A backgrounded browser has a different wall-clock frame rate.
    def settle(frames=8):
        page.evaluate(
            """n=>new Promise(done=>{const step=()=>--n?requestAnimationFrame(step):done();requestAnimationFrame(step);})""",
            frames,
        )

    try:
        page.route("http://cubism.local/**", serve)
        page.goto("http://cubism.local/index.html")
        canvas = page.locator('canvas[data-ready="yes"]')
        canvas.wait_for(timeout=120_000)
        if enable_key:
            page.keyboard.press(enable_key)
            settle(45)
        control("tracking", value=False)
        control("hold", value=True)
        for axis, value in {
            "ParamEyeLOpen": 1,
            "ParamEyeROpen": 1,
            "ParamEyeBallX": 0,
            "ParamEyeBallY": 0,
            "ParamMouthOpenY": 0,
            "ParamAngleY": 0,
            "ParamAngleZ": 0,
        }.items():
            control("parameter", id=axis, value=value)
        columns = []

        def shot():
            columns.append(Image.open(io.BytesIO(canvas.screenshot())).convert("RGB"))

        control("frame", id="head")
        for angle in [-yaw, 0, yaw]:
            control("parameter", id="ParamAngleX", value=angle)
            settle()
            shot()
        head_anchor = canvas.get_attribute("data-head-anchor")
        eye_separation = canvas.get_attribute("data-eye-separation-px")
        control("parameter", id="ParamAngleX", value=0)
        control("frame", id="model")
        settle()
        shot()
        if expression:
            wanted = expression.casefold()
            entries = [
                e
                for e in catalog["expressions"]
                if wanted in (e["name"].casefold(), e["id"].casefold())
            ]
            if not entries:
                entries = [e for e in catalog["expressions"] if wanted in e["name"].casefold()]
            if len(entries) != 1:
                raise ValueError(
                    f"需要唯一的姿势名称 {expression}，该模型有 {[e['name'] for e in catalog['expressions']]}"
                )
            entry = entries[0]
            control("expression", id=entry["id"])
            settle(60)
            shot()
        moc_sha = hashlib.sha256((source / catalog["moc"]).read_bytes()).hexdigest()
        projection = {}
        if landmarks is not None:
            projection = native_projection(page, catalog, landmarks, moc_sha, yaw)
        chains = {}
        if catalog.get("physics"):
            chains = measure_drapery(source / catalog["physics"], {}).get("cubism", {})
        yaw_change = {}
        neutral = columns[1]
        for key, shot in (("left", columns[0]), ("right", columns[2])):
            red, green, blue = ImageChops.difference(neutral, shot).split()
            delta = ImageChops.lighter(ImageChops.lighter(red, green), blue)
            yaw_change[key] = round(
                100 * sum(delta.histogram()[9:]) / (delta.width * delta.height), 3
            )
        return columns, {
            "moc_sha256": moc_sha,
            "yaw_projection": projection,
            "displayed_texture_sha256": [
                hashlib.sha256((source / texture).read_bytes()).hexdigest()
                for texture in catalog["textures"]
            ],
            **{
                key: int(value)
                for key, attr in (
                    ("parameters", "data-parameter-count"),
                    ("drawables", "data-drawable-count"),
                    ("parts", "data-part-count"),
                )
                if (value := canvas.get_attribute(attr)) is not None
            },
            "physics_groups": catalog.get("physicsGroups", 0),
            "physics": {key: value for key, value in chains.items() if key != "settings"},
            "expressions": len(catalog["expressions"]),
            "motions": len(catalog["clips"]),
            "texture_count": len(catalog["textures"]),
            "expression": entry["name"] if expression else None,
            "startup_key": enable_key,
            "capture_size": [620, 670],
            "head_framing": head_anchor,
            "projected_eye_separation_px": float(eye_separation) if eye_separation else None,
            "yaw_changed_pixels_pct_at_rgb_delta_gt_8": yaw_change,
        }
    finally:
        page.close()


def compare_native(
    cfg, root, reference, *, yaw=25, expression=None, reference_expression=None, reference_key=None
):
    """Record genuine SDK draw calls. A commercial reference remains in its local Studio project."""
    if root.resolve() == reference.resolve() or not 1 <= yaw <= 40:
        raise ValueError("需要两个不同项目，左右转头范围为 1 到 40 度")
    first, second = sorted((root.resolve(), reference.resolve()))
    with (
        job_lock(first),
        job_lock(second),
        tempfile.TemporaryDirectory(prefix=".native-compare-", dir=root) as tmp,
        sync_playwright() as pw,
    ):
        options = {"args": ["--enable-unsafe-swiftshader"]}
        try:
            browser = pw.chromium.launch(channel="chrome", **options)
        except PlaywrightError:
            browser = pw.chromium.launch(**options)
        try:
            rows, stats = [], []
            local_view = None
            for job, expr, key in [
                (root, expression, None),
                (reference, reference_expression, reference_key),
            ]:
                folder = _native_folder(cfg, job, Path(tmp))
                frames, info = _capture(
                    browser,
                    folder,
                    yaw=yaw,
                    enable_key=key,
                    expression=expr,
                    landmarks=_landmark_surfaces(job),
                )
                rows.append(frames)
                stats.append({"job": job.name, "title": read_job(job)["title"], **info})
                if job == root and folder.resolve().is_relative_to(Path(tmp).resolve()):
                    local_view = folder
        finally:
            browser.close()
        thumb_w, thumb_h = 388, 419
        width = max(map(len, rows)) * thumb_w
        header, band, footer = 72, 37, 43
        sheet = Image.new("RGB", (width, header + 2 * (band + thumb_h) + footer), "#1b1b23")
        draw = ImageDraw.Draw(sheet)
        draw.text((16, 12), "角色对照 · 原生 Cubism 实拍", font=qa_font(26), fill="#fff8e9")
        labels = [f"向左 {yaw}°", "正视", f"向右 {yaw}°", "全身 · 常态", "全身 · 替换姿势"]
        for c, label in enumerate(labels[: width // thumb_w]):
            draw.text((c * thumb_w + 15, 47), label, font=qa_font(16), fill="#ceccd7")
        for row, (frames, info) in enumerate(zip(rows, stats, strict=True)):
            top = header + row * (band + thumb_h)
            draw.rectangle((0, top, width, top + band), fill="#2c2c37")
            draw.text((16, top + 5), info["title"], font=qa_font(20), fill="#fff8e9")
            for c, frame in enumerate(frames):
                sheet.paste(
                    frame.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS),
                    (c * thumb_w, top + band),
                )
        draw.text(
            (16, sheet.height - footer + 8),
            "相同 SDK、输入角及中性眼口；头部按眼区取景。两侧服饰、体型与姿势由各自模型提供。",
            font=qa_font(16),
            fill="#ceccd7",
        )
        qa = root / "qa"
        qa.mkdir(exist_ok=True)
        if local_view:
            # Keep the Cubism rehearsal in this job. The downloadable MIT wallpaper
            # continues to contain its own player and genuine rig.
            preview = qa / "native-view"
            if preview.exists():
                exchange_dirs(preview, local_view)
            else:
                local_view.rename(preview)
        out = qa / "native-reference-comparison.png"
        with tempfile.TemporaryDirectory(dir=qa) as staging:
            capture = Path(staging) / out.name
            sheet.save(capture)
            capture.replace(out)
        write_json(
            qa / "native-reference-comparison.json",
            {
                "runtime": "official Cubism Core for Web",
                "yaw_degrees": [-yaw, 0, yaw],
                "yaw_landmarks_method": (
                    "独立原生实例固定中性眼口与其余输入，只改变水平头角。"
                    "远近眼窝网格的宽比除以正脸宽比，鼻唇相对双眼中点的横移除以正脸眼距。"
                ),
                "models": stats,
            },
        )
        state = read_job(root)
        state["artifacts"].update(
            {
                "商业模型同屏对照": "qa/" + out.name,
                "模型对照取样": "qa/native-reference-comparison.json",
            }
        )
        write_json(root / "job.json", state)
        if state.get("status") in {"ready", "needs_review"}:
            write_delivery(root, state)
        return out
