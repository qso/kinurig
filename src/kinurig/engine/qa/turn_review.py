"""Review large turns, hidden hair coverage and the neckline in a delivered MOC."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from playwright.sync_api import Error as PlayerError
from playwright.sync_api import sync_playwright

from ..cubism_view.importer import _asset, _find_settings
from .native_comparison import _landmark_surfaces, native_projection
from .native_motion import _open_player
from .portrait_review import _hash
from .rear_hair import face_core
from .visual_qa import qa_font


def _decode(data):
    if not data:
        return None
    with Image.open(io.BytesIO(base64.b64decode(data))) as im:
        return im.convert("RGBA")


def _alpha(im):
    return np.asarray(im.getchannel("A"))


def _enclosed(alpha):
    """Ignore transparent areas connected to the frame, e.g. intentional silhouettes."""
    _, labels = cv2.connectedComponents(np.uint8(alpha < 36))
    outside = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    return (labels != 0) & ~np.isin(labels, outside)


def _neck(sweep):
    if not sweep:
        return {"status": "not_applicable"}
    p = np.asarray([s["coordinates"] for s in sweep]).reshape(len(sweep), -1, 2)
    rest = p[next(i for i, s in enumerate(sweep) if s["x"] == 0)]
    if len(rest) < 6 or np.ptp(rest[:, 1]) < 1:
        return {"status": "not_measured"}
    depth = (rest[:, 1].max() - rest[:, 1]) / np.ptp(rest[:, 1])
    base, shaft = depth >= 0.8, depth <= 0.25
    if base.sum() < 2 or not shaft.any():
        return {"status": "not_measured"}
    movement = p - rest
    tilt = np.ptp(movement[:, base, 1], axis=1)
    follow = movement[:, shaft, 0].mean(1)
    speed = np.diff(follow)
    travel = np.ptp(follow)
    return {
        "status": "measured",
        "samples": len(sweep),
        "base_vertices": int(base.sum()),
        "upper_vertices": int(shaft.sum()),
        "max_base_vertical_spread_px": round(float(tilt.max()), 4),
        "max_base_lateral_shift_px": round(float(abs(movement[:, base, 0]).max()), 4),
        "upper_lateral_range_px": round(float(travel), 4),
        "largest_step_fraction": round(float(abs(speed).max() / travel), 5)
        if travel > 0.1
        else None,
        "yaw_step": round(sweep[1]["x"] - sweep[0]["x"], 4),
        "curve": [
            [round(s["x"], 3), round(float(dx), 3), round(float(dy), 3)]
            for s, dx, dy in zip(sweep, follow, tilt, strict=True)
        ],
    }


def _temple_gap(frame, rest, location=None, *, pixels=None):
    """Transparent space between the turned cheek and remaining foreground hair.

    Follow each scanline's cheek edge, not the original frontal face rectangle.
    Only count samples that were opaque beside the neutral cheek. An open
    silhouette with no hair beyond the cheek is intentionally left alone.
    """
    if frame["front"] is None or not frame["x"]:
        return 0
    direction = 1 if frame["x"] > 0 else -1
    posed, base = [_alpha(f["face"])[:, ::direction] > 160 for f in (frame, rest)]
    y, x = np.nonzero(posed)
    if not len(x):
        return 0
    height, width = int(np.ptp(y)), int(np.ptp(x))
    rows = np.arange(round(height * 0.48), round(height * 0.76))
    span = np.arange(1, round(width * 0.12) + 1)
    if not len(rows) or not len(span):
        return 0

    def sample(f, mask):
        yy, xx = np.nonzero(mask)
        sy = yy.min() + np.rint(rows * np.ptp(yy) / height).astype(int)
        edge = mask.shape[1] - 1 - np.argmax(mask[sy, ::-1], axis=1)
        sx = edge[:, None] + np.rint(span * np.ptp(xx) / width).astype(int)
        clipped = np.minimum(sx, mask.shape[1] - 1)
        alpha = _alpha(f["all"])[:, ::direction][sy[:, None], clipped]
        return alpha, sy, sx

    now, scan, points = sample(frame, posed)
    before, _, _ = sample(rest, base)
    front = _alpha(frame["front"])[:, ::direction][scan] >= 160
    outer = front.shape[1] - 1 - np.argmax(front[:, ::-1], axis=1)
    sheltered = front.any(1)[:, None] & (points < outer[:, None])
    gap = np.uint8(sheltered & (now < 36) & (before >= 238))
    count, labels, components, _ = cv2.connectedComponentsWithStats(gap)
    if count < 2:
        return 0
    largest = int(components[1:, cv2.CC_STAT_AREA].argmax()) + 1
    if location is not None:
        # These rows curve with the cheek. Map component pixels back into the
        # unmirrored viewport before choosing one crop for every comparison.
        rows, columns = np.nonzero(labels == largest)
        xx, yy = points[rows, columns], scan[rows]
        if direction < 0:
            xx = posed.shape[1] - 1 - xx
        location["gap_xyxy"] = [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)]
        if pixels is not None:
            pixels.append(np.column_stack((xx, yy)) + 0.5)
    return int(components[largest, cv2.CC_STAT_AREA])


def _backing_at_peak(plate, vertices, triangles, points):
    """Intersect the actual component with native triangles at this instant.

    Test pixel centres, excluding degenerate triangles. A vertex hull would
    count the open space between forks as painted backing. Inside only
    establishes geometric support, not opacity or draw order.
    """
    mesh = np.asarray(vertices, dtype=float).reshape(-1, 2)
    faces = np.asarray(triangles, dtype=int).reshape(-1, 3)
    inside = np.zeros(len(points), dtype=bool)
    low, high = points.min(0), points.max(0)
    for tri in mesh[faces]:
        if (tri.min(0) > high).any() or (tri.max(0) < low).any():
            continue
        edges = np.roll(tri, -1, axis=0) - tri
        if abs(edges[0, 0] * edges[1, 1] - edges[0, 1] * edges[1, 0]) < 1e-8:
            continue
        offset = points[:, None, :] - tri
        sides = offset[:, :, 0] * edges[:, 1] - offset[:, :, 1] * edges[:, 0]
        inside |= (sides >= 0).all(1) | (sides <= 0).all(1)
    return {
        "plate": plate,
        "inside_mesh_px": int(inside.sum()),
        "outside_mesh_px": int((~inside).sum()),
    }


def _plate_stats(frame, core, rest):
    neutral = _alpha(rest["all"])
    face = _alpha(frame["face"])
    all_alpha = _alpha(frame["all"])
    exposed = core & (face < 36) & (neutral >= 238)
    row = {
        "requested": [frame["x"], frame["y"]],
        "actual": frame["actual"],
        "newly_exposed_px": int(exposed.sum()),
        "uncovered_px": int((exposed & (all_alpha < 36)).sum()),
        "enclosed_gap_px": int((exposed & _enclosed(all_alpha)).sum()),
        "temple_gap_px": _temple_gap(frame, rest),
    }
    if frame["rear"] is not None:
        backing = _alpha(frame["rear"])
        row.update(
            rear_support_pct=round(float((backing[core] >= 160).mean() * 100), 2),
            exposed_without_rear_px=int((exposed & (backing < 36)).sum()),
        )
    return row


def _matte(tiles):
    """Pick one contrasting background for the whole row, including teal or dark hair."""
    palette = np.array([[21, 105, 101], [240, 164, 44], [177, 38, 105], [58, 62, 155]], np.uint8)
    samples = np.concatenate([np.asarray(im)[::4, ::4].reshape(-1, 4) for im in tiles])
    opaque = samples[samples[:, 3] > 230, :3]
    if not len(opaque):
        return tuple(map(int, palette[0]))
    pixels = np.vstack((palette, opaque))
    lab = cv2.cvtColor(pixels[:, None, :], cv2.COLOR_RGB2LAB)[:, 0].astype(float)
    colors, art = np.split(lab, [len(palette)])
    distance = np.linalg.norm(colors[:, None] - art, axis=2)
    margin = np.quantile(distance, 0.05, axis=1)
    return tuple(map(int, palette[0 if margin[0] >= 48 else margin.argmax()]))


def reversal_panel(paper, sweeps, captures):
    """Use the exact rendered pixels from the worst sampled gap, without replaying a later pose."""
    if any(s.get("status") != "measured" for s in sweeps):
        return paper
    records = [s["frames"] for s in sweeps]
    candidates = (
        (r["temple_gap_px"], j, i) for j, rows in enumerate(records) for i, r in enumerate(rows)
    )
    size, selected, index = max(candidates, key=lambda r: r[0])
    if not size:
        return paper
    peak = records[selected][index]
    if len(sweeps) == 1:
        # Stay on the same side of the turn, even for the first or last sample.
        leg = [i for i, s in enumerate(records[0]) if s["turn"] == peak["turn"]]
        start = max(0, min(leg.index(index) - 1, len(leg) - 3))
        items = [(0, i) for i in leg[start : start + 3]]
    else:
        items = [(j, index) for j in range(len(records))]
        if any(
            records[j][i]["turn"] != peak["turn"]
            or records[j][i]["frame"] != peak["frame"]
            or records[j][i]["actual"] != peak["actual"]
            for j, i in items
        ):
            raise ValueError("换向复核未取得相同时间点与角度")

    margin, gap, height = 28, 12, 328
    width = (paper.width - margin * 2 - gap * (len(items) - 1)) // len(items)
    left, top, right, bottom = peak["gap_xyxy"]
    dx = max(117, right - left, round((bottom - top + 70) * width / (2 * height)))
    dy = round(dx * height / width)
    cx = max(dx, min((left + right) // 2, sweeps[0]["viewport"][0] - dx))
    cy = max(dy, min((top + bottom) // 2, sweeps[0]["viewport"][1] - dy))
    box = (cx - dx, cy - dy, cx + dx, cy + dy)
    tiles = [_decode(captures[j][i]).crop(box) for j, i in items]
    matte = _matte(tiles)
    panel = Image.new("RGB", (paper.width, paper.height + height + 128), "#fbfaf7")
    panel.paste(paper)
    draw = ImageDraw.Draw(panel)
    y = paper.height
    a, b = peak["actual"]["x"], peak["actual"]["y"]
    title = f"Reversal {peak['turn']}     /     Yaw {a:+g}°    Pitch {b:+g}°"
    note = "Background    /    60 Hz"
    draw.text((margin, y + 21), title, font=qa_font(24), fill="#262541", anchor="lm")
    x = paper.width - margin
    swatch = x - round(draw.textlength(note, font=qa_font(20))) - 34
    draw.rounded_rectangle((swatch, y + 10, swatch + 21, y + 31), radius=4, fill=matte)
    draw.text((x, y + 21), note, font=qa_font(20), fill="#44425a", anchor="rm")
    for col, (j, i) in enumerate(items):
        frame = records[j][i]
        im = tiles[col].resize((width, height), Image.Resampling.LANCZOS)
        x = margin + col * (width + gap)
        draw.rectangle((x, y + 49, x + width - 1, y + 48 + height), fill=matte)
        panel.paste(im, (x, y + 49), im)
        caption = f"Frame {frame['frame']}    ·    {frame['temple_gap_px']:,} px²"
        draw.text((x, y + height + 78), caption, font=qa_font(21), fill="#44425a", anchor="lm")
        preview = sweeps[j].setdefault(
            "sheet", {"crop_xyxy": list(box), "sample_indices": [], "background_rgb": list(matte)}
        )
        preview["sample_indices"].append(i)
    return panel


def _sheet(poses, output, transitions, captures):
    """A single camera for the turn grid. The bottom row shows the hidden surface."""
    w, h, margin, gap = 480, 412, 28, 8
    width = 2 * margin + 3 * w + 2 * gap
    corners = poses[11:]
    extra = 368 if corners else 0
    paper = Image.new("RGB", (width, 2 * margin + 118 + 4 * h + 3 * gap + 68 + extra), "#fafaf8")
    draw = ImageDraw.Draw(paper)
    dark, muted = "#262541", "#6c6c81"
    draw.text((margin, margin - 3), "Head turns and underpaint", font=qa_font(35), fill=dark)
    draw.text(
        (width - margin, margin + 19),
        "CUBISM   /   MOC3",
        font=qa_font(19),
        anchor="rm",
        fill=muted,
    )

    def title(x, y, text):
        draw.text((x, y), text, font=qa_font(21), fill=muted, anchor="lm")

    def tile(img, col, y, background):
        layer = img.resize((w, h), Image.Resampling.LANCZOS)
        x = margin + col * (w + gap)
        draw.rectangle((x, y, x + w - 1, y + h - 1), fill=background)
        paper.paste(layer, (x, y), layer)

    for i, frame in enumerate(poses[:9]):
        col, row = i % 3, i // 3
        if i < 3:
            title(
                margin + col * (w + gap),
                margin + 81,
                "Front" if not frame["x"] else f"Yaw  {frame['x']:+g}°",
            )
        y = margin + 113 + row * (h + gap)
        tile(frame["all"], col, y, "#e9edf2")
        if col == 0:
            label = ["Up", "Level", "Down"][row]
            if frame["y"]:
                label += f"  {frame['y']:+g}°"
            draw.text((margin + 14, y + 12), label, font=qa_font(17), fill=dark)
    heads = [poses[9], poses[4], poses[10]] if len(poses) > 9 else poses[3:6]
    y = margin + 113 + 3 * (h + gap) + 62
    for col, frame in enumerate(heads):
        rear = col == 1 and frame["rear"] is not None
        title(margin + col * (w + gap), y - 33, "Rear hair" if rear else f"Yaw  {frame['x']:+g}°")
        tile(frame["rear"] if rear else frame["all"], col, y, "#575970" if rear else "#e9edf2")
    if corners:
        y += h + 60
        step = (width - 2 * margin + gap) // 4
        for i, frame in enumerate(corners):
            x = margin + i * step
            label = f"Yaw {frame['x']:+g}°   Pitch {frame['y']:+g}°"
            title(x, y - 30, label)
            im = frame["all"].resize(
                (step - gap, round((step - gap) * 660 / 768)), Image.Resampling.LANCZOS
            )
            draw.rectangle((x, y, x + im.width - 1, y + im.height - 1), fill="#a4afbd")
            paper.paste(im, (x, y), im)
    reversal_panel(paper, [transitions], [captures]).save(output)


def capture_temples(browser, folder, *, yaw=45, pitch=30, captures=None, plate=None, observe=None):
    """Stress the overlap on direction reversals, independent of static pose order."""
    page = _open_player(browser, folder, 780, track_surfaces=False, measure_reveal=True)
    try:
        page.set_viewport_size({"width": 768, "height": 660})
        report = page.evaluate(
            Path(__file__).with_name("turn_capture.js").read_text(),
            {
                "transitions": True,
                "inspectPlate": observe is None and bool(plate),
                "yaw": yaw,
                "pitch": pitch,
                "color": captures is not None or observe is not None,
                "plate": plate,
            },
        )
    finally:
        page.close()
    if report["status"] != "measured":
        return report
    poses = report.pop("frames")
    samples = []
    peak_points = None
    peak_area = 0
    turn = 0
    for i, pose in enumerate(poses):
        if any(abs(pose["actual"][k] - pose[k]) > 0.1 for k in ("x", "y")):
            return {"status": "not_measured", "reason": "未达到换向角度"}
        frame = {"x": pose["x"], **{k: _decode(pose[k]) for k in ("face", "all", "front")}}
        if not frame["face"].getbbox():
            return {"status": "not_measured", "reason": "无法取得换向时的脸底"}
        if not i:
            rest = frame
            continue
        if pose["at"] == 1:
            turn += 1
        sample = {"actual": pose["actual"], "frame": pose["at"], "turn": turn}
        pixels = [] if report.get("triangles") and pose.get("plate") else None
        sample["temple_gap_px"] = _temple_gap(frame, rest, sample, pixels=pixels)
        if pixels and sample["temple_gap_px"] > peak_area:
            peak_area = sample["temple_gap_px"]
            peak_points = pose["plate"], pixels[0]
        samples.append(sample)
        if observe is not None:
            observe(pose, frame["all"])
        if captures is not None:
            captures.append(pose["all"])
    worst = max(samples, key=lambda v: v["temple_gap_px"])
    if peak_points is not None:
        vertices, points = peak_points
        worst["backing"] = _backing_at_peak(plate, vertices, report["triangles"], points)
    return {
        "status": "measured",
        "fps": 60,
        "viewport": [768, 660],
        "samples": len(samples),
        "affected": sum(s["temple_gap_px"] > 0 for s in samples),
        "max_temple_gap_px": worst["temple_gap_px"],
        "peak": worst if worst["temple_gap_px"] else None,
        "frames": samples,
    }


def capture_hold(browser, folder, yaw, support=None):
    """Start a clean physics history, independent of the number/order of photographs."""
    support = support or {}
    page = _open_player(browser, folder, 440, track_surfaces=False)
    try:
        page.set_viewport_size({"width": 495, "height": 440})
        hold = page.evaluate(
            Path(__file__).with_name("crown_hold.js").read_text(),
            {
                "face": support.get("face", "ArtMeshFace"),
                "plate": support.get("plate", "ArtMeshBackHair"),
                "yaw": min(30, yaw),
            },
        )
        if hold["status"] == "measured":
            settings = json.loads((folder / "cubism-view.json").read_bytes())
            name = settings.get("physics")
            if name:
                path = _asset(folder, name, ".physics3.json")
                hold["release"] = page.evaluate(
                    Path(__file__).with_name("release_response.js").read_text(),
                    {
                        "face": hold["face"],
                        "plate": hold["plate"],
                        "yaw": min(30, yaw),
                        "physics": path.read_text(encoding="utf-8-sig"),
                    },
                )
        return hold
    finally:
        page.close()


def model_digests(folder, settings=None, *, packaged=False):
    """Identify the actual geometry and spring configuration used for a measurement."""
    folder = folder.resolve()
    if packaged:
        file = _find_settings(folder)
        settings = json.loads(file.read_text(encoding="utf-8-sig"))["FileReferences"]
        folder = file.parent
    elif settings is None:
        settings = json.loads((folder / "cubism-view.json").read_bytes())
    result = {}
    for key, ext in (("moc", ".moc3"), ("physics", ".physics3.json")):
        name = settings.get(key.title() if packaged else key)
        result[key + "_sha256"] = _hash(_asset(folder, name, ext)) if name else None
    if not result["moc_sha256"]:
        raise ValueError("取景缺少原生模型文件")
    return result


def photograph(folder, output, landmarks=None, *, support=None):
    """Measure the actual exported model. Missing art is reported, never synthesized."""
    folder = Path(folder).resolve()
    settings = json.loads((folder / "cubism-view.json").read_bytes())
    digests = model_digests(folder, settings)
    digest = digests["moc_sha256"]
    with sync_playwright() as pw:
        opts = {"args": ["--enable-unsafe-swiftshader"]}
        try:
            browser = pw.chromium.launch(channel="chrome", **opts)
        except PlayerError:
            browser = pw.chromium.launch(**opts)
        try:
            page = _open_player(browser, folder, 780, track_surfaces=False, measure_reveal=True)
            page.set_viewport_size({"width": 768, "height": 660})
            report = page.evaluate(Path(__file__).with_name("turn_capture.js").read_text())
            report.update(digests)
            if report["status"] != "measured":
                return report
            if landmarks is None:
                landmarks = _landmark_surfaces(folder.parent.parent)
            report["projection"] = native_projection(
                page, settings, landmarks, digest, min(30, report["yaw"]), allow_partial=True
            )
            try:
                report["topology"] = page.evaluate(
                    Path(__file__).with_name("native_topology.js").read_text()
                )
                report["topology"].update(digests)
            except (PlayerError, OSError):
                report["topology"] = {"status": "not_measured"}
            page.close()
            report["crown_hold"] = capture_hold(browser, folder, report["yaw"], support)
            # Always measure visible overlap when possible, even on older
            # revisions. Only a registered backing may trigger the automatic gate.
            captures = []
            if report["rear_count"]:
                report["temple_transitions"] = capture_temples(
                    browser, folder, captures=captures, plate=(support or {}).get("plate")
                )
        finally:
            browser.close()
    frames = report.pop("frames")
    report["neck"] = _neck(report.pop("sweep"))
    for frame in frames:
        for name in ("face", "all", "rear", "front"):
            frame[name] = _decode(frame[name])
        if any(abs(frame["actual"][k] - frame[k]) > 0.1 for k in ("x", "y")):
            return {
                "status": "not_measured",
                "reason": "原生头姿未达到取样角度",
                "moc_sha256": digest,
            }
    core = face_core(_alpha(frames[4]["face"]))
    if core is None:
        return {"status": "not_measured", "reason": "原生脸底的有效范围过小", "moc_sha256": digest}
    report["core_px"] = int(core.sum())
    report["frames"] = [_plate_stats(row, core, frames[4]) for row in frames]
    _sheet(frames, output, report.get("temple_transitions", {}), captures)
    report["image_sha256"] = _hash(output)
    return report


def _projection_delta(record, projection):
    """Compare normalized measurements, since grouping may change the MOC bytes."""
    if projection.get("status") != "measured":
        return None
    expected = next((t["after"] for t in record["trials"] if t["gain"] == record["gain"]), {})
    observed = projection.get("compound", {})
    if len(expected) != 6 or not expected.keys() <= observed.keys():
        return None
    return {
        field: round(max(abs(observed[k][field] - expected[k][field]) for k in expected), 6)
        for field in next(iter(expected.values()))
    }


def summary(report, features, *, delivered=None):
    """Check the packaged portrait against its fitted poses, independent of its file name."""
    fitted = features.get("yaw_projection") or {}
    follow = features.get("material_motion", {}).get("follow_through", {})
    supported = follow.get("temples", {})
    anchored = follow.get("scalp", {}).get("status") == "anchored"
    fitted_cap = bool(
        supported.get("compact")
        and supported.get("applied")
        and supported.get("contact", {}).get("accepted")
    )
    calibrated = fitted.get("applied") and fitted.get("mode") == "calibrated_native_surface"
    if report["status"] != "measured":
        info = {"status": report["status"]}
        if calibrated or anchored or fitted_cap:
            info["issues"] = ["原生模型缺少已校准头姿的取景复核"]
        return info
    rows, neck = report["frames"], report["neck"]
    generated = (features.get("material_motion", {}).get("neck") or {}).get("mode") == "shaft"
    peak_gap = max(r["enclosed_gap_px"] for r in rows)
    issues = []
    if delivered:
        try:
            expected = model_digests(delivered.parent, packaged=True)
            if any(report.get(k) != v for k, v in expected.items()):
                issues.append("头姿实测与交付包的模型或物理指纹不一致")
        except (ValueError, OSError, KeyError):
            issues.append("无法核对交付包的模型和物理文件")
    if calibrated:
        delta = _projection_delta(fitted, report["projection"])
        report["fitted_projection_delta"] = delta
        if not delta or any(v > (0.12 if k == "eye_line_deg" else 0.003) for k, v in delta.items()):
            issues.append("成品转头投影与校准通过的六组侧转姿态不一致")
    if generated and neck["status"] == "measured":
        if neck["max_base_vertical_spread_px"] > 0.25:
            issues.append("转头带动了颈部下缘的垂直倾斜")
        if (neck["largest_step_fraction"] or 0) > 0.09:
            issues.append("颈部转头的单步位移突增")
    if report["rear_count"] and peak_gap > max(12, report["core_px"] * 0.001):
        issues.append("移开脸底后，原先被遮挡的区域出现内部透明缺口")
    hold = report["crown_hold"]
    peak_root = max((a["root_peak_pct"] for a in hold.get("holds", ())), default=None)
    peak_tip = max((a["tip_peak_pct"] for a in hold.get("holds", ())), default=None)
    release = hold.get("release", {})
    horizontal = {
        r["turn_frames"]: r for r in release.get("results", ()) if r["axis"] == "ParamAngleX"
    }
    # Preserve older reports and short styles. These are engineering alarms
    # for a discontinuity or a stalled carrier, not aesthetic scores.
    if anchored and follow["scalp"].get("release"):
        if not {1, 15, 30}.issubset(horizontal):
            issues.append("缺少独立的后发快转、缓转与急停回放")
        else:
            if horizontal[1]["max_tip_step"] > 10 or any(
                horizontal[n]["max_tip_step"] > 6 for n in (15, 30)
            ):
                issues.append("转头停稳后发梢出现单帧突跳，请复核摆链长度和输入范围")
            if horizontal[15]["mirrored_tip_span"] < 0.05 * horizontal[15]["angle"]:
                issues.append("快转后长发几乎没有回摆，请检查共用摆链及输出挂点")
    temple_gap = max(r["temple_gap_px"] for r in rows)
    transitions = report.get("temple_transitions", {})
    temple_gate = bool((anchored or fitted_cap) and supported.get("plate"))
    if anchored and temple_gate:
        if hold["status"] != "measured":
            issues.append("未取得后发贴合头部的原生回放")
        elif peak_root is not None and peak_root > 4.0:
            issues.append("保持转头姿势时，后发上段仍有过大滑移")
    if temple_gate:
        limit = max(18, report["core_px"] * 0.0035)
        if temple_gap > limit:
            issues.append("侧脸与前发之间出现明显的新增透明区域，请检查鬓角底画")
        if transitions.get("status") != "measured" and (
            fitted_cap or transitions.get("status") != "not_applicable"
        ):
            issues.append("未能复核换向时的鬓角遮挡")
        elif transitions.get("max_temple_gap_px", 0) > limit:
            issues.append("发束换向时鬓角短暂露底，请检查后发余量")
    return {
        "status": "review" if issues else "measured",
        "frames": len(rows),
        "projection_status": report["projection"]["status"],
        "projection_missing": report["projection"].get("missing", []),
        "fitted_projection": bool(calibrated),
        "scalp_status": follow.get("scalp", {}).get("status", "not_applicable"),
        "neck_shaft": generated,
        "temple_adjusted": bool(supported.get("applied")),
        "temple_gate": temple_gate,
        "hold_status": hold["status"],
        "release_status": release.get("status", "not_applicable"),
        "release_yaw": {
            str(n): {k: v for k, v in row.items() if k != "runs"} for n, row in horizontal.items()
        },
        "reversal_status": transitions.get("status", "not_applicable"),
        "max_enclosed_gap_px": peak_gap,
        "max_temple_gap_px": temple_gap,
        "reversal_samples": transitions.get("samples", 0),
        "reversal_affected": transitions.get("affected"),
        "max_reversal_gap_px": transitions.get("max_temple_gap_px"),
        "root_hold_peak_pct_face_width": peak_root,
        "tip_hold_peak_pct_face_width": peak_tip,
        "neck_samples": neck.get("samples", 0),
        "neck_step_fraction": neck.get("largest_step_fraction"),
        "issues": issues,
    }
