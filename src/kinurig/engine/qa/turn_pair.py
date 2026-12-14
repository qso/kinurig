"""Native, same-art turn comparison across jobs, including separately released builds."""

from __future__ import annotations

import hashlib
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

from PIL import Image, ImageDraw
from playwright.sync_api import Error as PlayerError
from playwright.sync_api import sync_playwright

from ..cubism_view.importer import _asset
from ..pipeline import SOURCE, TARGETS, read_job, write_json
from .native_comparison import _landmark_surfaces, native_projection
from .native_motion import _open_player
from .portrait_review import _hash
from .turn_review import (
    _decode,
    capture_hold,
    capture_temples,
    model_digests,
    photograph,
    reversal_panel,
    summary,
)
from .visual_qa import qa_font


def _artwork(root):
    """A layout can contain a cropped reference as well as an original drawing.

    Normalize decoded pixels, since protected layout import re-encodes PNGs.
    Also require equal canvas sizes and the same registered reference, when
    present. A pair of missing or blank files never counts as a match.
    """
    folder = root / SOURCE
    data = json.loads((folder / "layout_manifest.json").read_bytes())
    canvas = [data["canvas"][k] for k in ("width", "height")]
    digest = hashlib.sha256()
    digest.update(json.dumps(canvas).encode())
    sources = [root / "input.png", folder / "character_original.png"]
    original = next((f for f in sources if f.is_file()), None)
    if original:
        with Image.open(original) as im:
            digest.update(f"art{im.size}".encode())
            rgba = im.convert("RGBA")
            if not rgba.getbbox():
                raise ValueError("Empty reference")
            digest.update(rgba.tobytes())
    ref = next((row for row in data["layers"] if row.get("reference")), None)
    if ref:
        with Image.open(_asset(folder, ref["image"]["path"], ".png")) as im:
            digest.update(json.dumps(ref["rect"], sort_keys=True).encode())
            digest.update(f"ref{im.size}".encode())
            rgba = im.convert("RGBA")
            if not rgba.getbbox():
                raise ValueError("Empty reference")
            digest.update(rgba.tobytes())
    if original is None and not ref:
        raise ValueError("No registered reference")
    return digest.hexdigest()


def _identity(root):
    folder = root / "qa/native-view"
    hashes = model_digests(folder)
    if hashes != model_digests(root / TARGETS["vtube"], packaged=True):
        raise ValueError("The preview and exported rig differ")
    return {"revision": root.name, "artwork_sha256": _artwork(root), **hashes}


def _framing(boxes, width, height, *, scale, around_chin=False):
    left = min(b[0] for b in boxes)
    right = max(b[2] for b in boxes)
    top = min(b[1] for b in boxes)
    bottom = max(b[3] for b in boxes)
    span = max(right - left, (bottom - top) * width / height)
    if around_chin:
        span = right - left
    dx = int(span * scale / 2)
    dy = round(dx * height / width)
    cx = (left + right) // 2
    cy = int(top + 0.77 * (bottom - top)) if around_chin else (top + bottom) // 2
    return (cx - dx, cy - dy, cx + dx, cy + dy)


def _sheet(frames, labels, poses, output, sweeps, captures):
    # The same crop is applied to both exports. Never follow a moving landmark
    # independently on either side, which would conceal registration errors.
    width, height = 610, 422
    gap, gutter = 12, 28
    paper = Image.new(
        "RGB", (width * 2 + gap + gutter * 2, 144 + 3 * (height + 57) + gutter), "#fbfaf7"
    )
    ink, accent, muted = "#242439", "#18695f", "#66657c"
    draw = ImageDraw.Draw(paper)
    draw.text((gutter, 22), "Head turns", font=qa_font(38), fill=ink)
    draw.text(
        (paper.width - gutter, 48), "CUBISM    /    MOC3", font=qa_font(19), fill=muted, anchor="rm"
    )
    columns = [gutter, gutter + width + gap]
    for i, (x, label) in enumerate(zip(columns, labels, strict=True)):
        tone = accent if i else muted
        draw.line((x, 87, x + width, 87), fill=tone, width=3)
        draw.text((x + 3, 100), label, font=qa_font(24), fill=tone)
    boxes = [col[0]["face"].getbbox() for col in frames]
    if not all(boxes):
        raise ValueError("原生脸底为空，无法使用相同取景")
    crop = _framing(boxes, width, height, scale=1.76, around_chin=True)
    details = [col[-1]["detail"] for col in frames]
    inset = None
    if all(im and im.getbbox() for im in details):
        inset = _framing([im.getbbox() for im in details], 138, 300, scale=1.12)

    def paste(im, box, size, at, color):
        layer = im.crop(box).resize(size, Image.Resampling.LANCZOS)
        bg = Image.new("RGB", size, color)
        bg.paste(layer, mask=layer.getchannel("A"))
        paper.paste(bg, at)

    for row, (x, y) in enumerate(poses[1:], start=1):
        start = 144 + (row - 1) * (height + 57)
        direction = f"Yaw {x:+g}°   Pitch {y:+g}°"
        draw.text((gutter, start + 21), direction, font=qa_font(22), anchor="lm", fill=ink)
        hint = ["Far eye and brow", "Jaw and collar", "Temple overlap"][row - 1]
        draw.text(
            (paper.width - gutter, start + 21), hint, font=qa_font(21), anchor="rm", fill=muted
        )
        top = start + 46
        for col, origin in enumerate(columns):
            paste(frames[col][row]["all"], crop, (width, height), (origin, top), "#e6eaf0")
            if row == 3 and inset:
                # Put the inset opposite the turn so the far temple stays visible.
                left = origin + 10 if x > 0 else origin + width - 148
                draw.rectangle(
                    (left, top + height - 348, left + 137, top + height - 311),
                    fill="#393e55",
                )
                paste(details[col], inset, (138, 300), (left, top + height - 310), "#484e67")
                draw.text(
                    (left + 69, top + height - 330),
                    "Strand",
                    font=qa_font(17),
                    anchor="mm",
                    fill="#f5f6f9",
                )
    reversal_panel(paper, sweeps, captures).save(output)


def _take(browser, roots, labels, output):
    jobs = [read_job(r) for r in roots]
    script = Path(__file__).with_name("turn_capture.js").read_text()
    pages, limits = [], []
    rows = [_identity(r) for r in roots]
    if rows[0]["artwork_sha256"] != rows[1]["artwork_sha256"]:
        raise ValueError("Artwork or registration changed")
    for root in roots:
        folder = root / "qa/native-view"
        page = _open_player(browser, folder, 940, track_surfaces=False, measure_reveal=True)
        page.set_viewport_size({"width": 1100, "height": 940})
        bounds = page.evaluate(script, {"limits": True})
        if bounds["status"] != "measured":
            raise ValueError(bounds["reason"])
        pages.append(page)
        limits.append(bounds)
    x = min(r["yaw"] for r in limits)
    y = min(r["pitch"] for r in limits)
    candidates = [
        (v["before"]["folded_poses"], name, group["before"][name]["first"]["ParamAngleX"])
        for group in jobs[1].get("rig_features", {}).get("strand_projection", [])
        if group.get("applied")
        for name, v in group["verification"].items()
        if all(name in r["ids"] for r in limits)
    ]
    _, detail, turn = max(candidates, default=(0, None, x))
    direction = -1 if turn < 0 else 1
    poses = [(0, 0), (-direction * min(30, x), min(25, y)), (direction * x, 0), (direction * x, -y)]
    frames = []
    for folder, page, info in zip(roots, pages, rows, strict=True):
        data = page.evaluate(script, {"poses": poses, "detail": detail})
        actual = [[r["actual"][k] for k in ("x", "y")] for r in data]
        if any(
            abs(x - y) > 0.1
            for a, b in zip(poses, actual, strict=True)
            for x, y in zip(a, b, strict=True)
        ):
            raise ValueError("两个模型未达到指定的同步角度")
        catalog = json.loads((folder / "qa/native-view/cubism-view.json").read_bytes())
        info["projection"] = native_projection(
            page,
            catalog,
            _landmark_surfaces(folder),
            info["moc_sha256"],
            min(30, x),
            allow_partial=True,
        )
        info["actual"] = actual
        frames.append([{k: _decode(r[k]) for k in ("all", "face", "detail")} for r in data])
        page.close()
    captures = []
    for root, job, info in zip(roots, jobs, rows, strict=True):
        follow = job.get("rig_features", {}).get("material_motion", {}).get("follow_through", {})
        info["crown_hold"] = capture_hold(
            browser, root / "qa/native-view", x, follow.get("temples")
        )
        captures.append([])
        info["temple_transitions"] = capture_temples(
            browser,
            root / "qa/native-view",
            yaw=x,
            pitch=y,
            captures=captures[-1],
            plate=(follow.get("temples") or {}).get("plate"),
        )
        current = _identity(root)
        if any(info[k] != v for k, v in current.items()):
            raise ValueError("取景期间交付版本已变化，请重试")
    _sheet(frames, labels, poses, output, [r["temple_transitions"] for r in rows], captures)
    return {"poses": poses, "detail": detail, "models": rows, "image_sha256": _hash(output)}


@contextmanager
def _fresh(output):
    """Publish the complete report at once and never update an existing directory."""
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        staging = Path(folder) / "report"
        staging.mkdir()
        yield staging
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staging.rename(output)


def inspect_turn(root, output, revision):
    """Rerender a revision with the installed inspector, including legacy builds."""
    from ..config import load_config
    from .edit_map import collect_map

    job = read_job(root)
    features = job.get("rig_features", {})
    follow = features.get("material_motion", {}).get("follow_through", {})
    with _fresh(output) as staging:
        image = staging / "native-turn-review.png"
        proof = photograph(root / "qa/native-view", image, support=follow.get("temples"))
        metrics = summary(proof, features, delivered=root / TARGETS["vtube"] / "character.moc3")
        metrics["edit_map"] = collect_map(
            root / SOURCE / "layout_manifest.json",
            root / "qa/native-view",
            root / TARGETS["vtube"],
            proof.get("topology", {}),
            load_config(),
            job.get("part_controls", []),
            output=staging,
        )
        proof.update(revision=root.name, workflow=revision.get("workflow"), summary=metrics)
        write_json(image.with_suffix(".json"), proof)
        result = {"report": str(output / image.with_suffix(".json").name), "summary": metrics}
        if metrics["edit_map"].get("matched"):
            result.update(
                edit_index=str(output / "edit-map.csv"), edit_map=str(output / "edit-map.json")
            )
        if image.is_file():
            result["sheet"] = str(output / image.name)
        return result


def compare_turns(previous, current, output, labels):
    """Render fixed poses and independent spring holds without mutating revisions."""
    roots = (previous, current)
    with _fresh(output) as staging:
        image = staging / "turn-comparison.png"
        with sync_playwright() as pw:
            args = ["--enable-unsafe-swiftshader"]
            try:
                browser = pw.chromium.launch(channel="chrome", args=args)
            except PlayerError:
                browser = pw.chromium.launch(args=args)
            try:
                proof = _take(browser, roots, labels, image)
            finally:
                browser.close()
        proof.update(format="kinurig-turn-comparison", version=1, labels=labels)
        write_json(image.with_suffix(".json"), proof)
        return {
            "sheet": str(output / image.name),
            "report": str(output / image.with_suffix(".json").name),
        }
