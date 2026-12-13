"""Check live momentary controls through Chromium input and visible native mesh geometry."""

from pathlib import Path

KEYS = {"talk": "Space", "arm-left": "q", "arm-right": "e", "leg-left": "a", "leg-right": "d"}


def _pressed(page):
    return page.locator('[data-gesture][aria-pressed="true"]').evaluate_all(
        "(nodes)=>nodes.map(n=>n.dataset.gesture)"
    )


def _center(page, control):
    box = page.locator(f'[data-gesture="{control}"]').bounding_box()
    if not box:
        raise ValueError(f"试玩按钮不可见 {control}")
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


def _mouth_cycle(samples, extent):
    # Require opening, closing and reopening during the same sustained key press.
    # Some lip rigs only deform geometry, while others switch paint on and off.
    values = [max(s["p95_px"] / extent, s["opacity_delta"] * 0.03) for s in samples]
    high = max(values, default=0)
    phases = {}
    if high < 0.001:
        return phases
    for sample, value in zip(samples, values, strict=True):
        if not phases and value >= high * 0.45:
            phases["opened"] = sample
        elif len(phases) == 1 and value <= high * 0.12:
            phases["closed_again"] = sample
        elif len(phases) == 2 and value >= high * 0.45:
            phases["reopened"] = sample
            break
    return phases


def _measure(page, advance, ids, press, release, extent):
    page.evaluate("gestureObservation.start()")
    try:
        location = press()
        advance(page, 1.35 if "talk" in ids else 0.48)
        held = _pressed(page)
        frame = page.evaluate("gestureObservation.end()")
    finally:
        release()
    advance(page, 1.20)
    rest = page.evaluate("gestureObservation.snapshot()")
    released = not _pressed(page)
    target = {name: frame["peak"][name] for name in ids if name in frame["peak"]}
    unverified = [name for name in ids if name not in target]
    other = {name: value for name, value in frame["peak"].items() if name not in ids}
    moving = all(
        v["p95_px"] >= max(0.5, extent * 0.002) or (name == "talk" and v["opacity_delta"] >= 0.35)
        for name, v in target.items()
    )
    target_px = max((s["p95_px"] for s in target.values()), default=0)
    opposite = max((s["max_px"] for s in other.values()), default=0)
    leak_alpha = max((s["opacity_delta"] for s in other.values()), default=0)
    return_px = max((s["max_px"] for s in rest.values()), default=0)
    return_alpha = max((s["opacity_delta"] for s in rest.values()), default=0)
    phases = _mouth_cycle(frame["mouth"], extent) if "talk" in ids else None
    cycled = len(phases) == 3 if phases is not None else None
    passed = (
        sorted(ids) == sorted(held)
        and not unverified
        and frame["frames"] >= 4
        and moving
        and opposite <= max(1.0, target_px * 0.03)
        and leak_alpha <= 0.05
        and return_px <= max(0.75, extent * 0.0005)
        and return_alpha <= 0.03
        and released
        and cycled is not False
    )
    return {
        "status": "pass" if passed else "review",
        "requested": ids,
        "pressed": held,
        "target_meshes": target,
        "unidentified_mesh_groups": unverified,
        "other_meshes": other,
        "other_peak_px": opposite,
        "other_peak_opacity_delta": leak_alpha,
        "return_peak_px": return_px,
        "return_peak_opacity_delta": return_alpha,
        "released": released,
        "opened_closed_reopened": cycled,
        "mouth_phases": phases,
        "observed_frames": frame["frames"],
        "input_target": location,
    }


def _over_mesh(page, advance, control):
    # Triangle geometry identifies potential touch points. The real pointer
    # must activate the intended control before this candidate counts as a hit.
    points = page.evaluate("id=>gestureObservation.points(id)", control)
    for point in points:
        page.mouse.move(point["x"], point["y"])
        page.mouse.down()
        if _pressed(page) == [control]:
            page.evaluate("gestureObservation.start()")
            return {"mesh": point["mesh"], "css_px": [point["x"], point["y"]]}
        page.mouse.up()
        advance(page, 1.0)
    return {"unmatched_candidates": len(points)}


def measure_gestures(page, advance, *, packaged, part_controls=()):
    dock = page.locator("#interaction-dock")
    if not dock.count():
        return {
            "status": "review" if packaged else "not_supported",
            "reason": "成品页面未挂载身体互动控件" if packaged else "这个旧播放器没有按住互动面板",
        }
    buttons = dock.locator("[data-gesture]").evaluate_all("(els)=>els.map(b=>b.dataset.gesture)")
    page.evaluate(
        Path(__file__).with_suffix(".js").read_text(),
        [row["mesh"] for row in part_controls if row.get("mesh")],
    )
    info = page.evaluate("({extent:gestureObservation.extent, meshes:gestureObservation.groups})")
    extent = info["extent"]
    report = {
        "status": "review",
        "model_extent_px": extent,
        "mesh_groups": info["meshes"],
        "method": (
            "Chromium 正常加载成品。在工作台固定姿态并关闭风场后采集基准，使用真实键盘、鼠标、"
            "Chromium 触摸仿真输入。每帧读取原生可见网格顶点和透明度，再解除固定并核对待机轨。"
        ),
        "thresholds": {
            "target_p95_px": max(0.5, extent * 0.002),
            "max_other_relative_to_target": 0.03,
            "other_floor_px": 1.0,
            "max_other_opacity_delta": 0.05,
            "max_return_px": max(0.75, extent * 0.0005),
            "max_return_opacity_delta": 0.03,
        },
        "available": buttons,
        "keyboard": {
            id_: {"status": "not_supported", "reason": "此包没有该独立控件"}
            for id_ in KEYS
            if id_ not in buttons
        },
    }
    if not buttons:
        page.evaluate("gestureObservation.stop()")
        report.update(status="not_applicable", reason="这个模型没有可单动的嘴或四肢")
        return report
    base = page.evaluate("gestureObservation.baseTrack()")
    old_viewport = page.viewport_size
    cdp = None
    try:
        page.evaluate("gestureObservation.fixed(true)")
        advance(page, 1.25)
        page.evaluate("gestureObservation.neutral()")
        outcomes = []
        for id_, key in KEYS.items():
            if id_ not in buttons:
                continue
            measured = _measure(
                page,
                advance,
                [id_],
                lambda key=key: page.keyboard.down(key),
                lambda key=key: page.keyboard.up(key),
                extent,
            )
            report["keyboard"][id_] = measured
            outcomes.append(measured)
        control = next((id_ for id_ in KEYS if id_ != "talk" and id_ in buttons), buttons[0])

        def mouse_press():
            xy = _center(page, control)
            page.mouse.move(*xy)
            page.mouse.down()
            return {"button": control, "css_px": list(xy)}

        def release_outside():
            page.mouse.move(2, 2)
            page.mouse.up()

        report["mouse_capture"] = _measure(
            page, advance, [control], mouse_press, release_outside, extent
        )
        outcomes.append(report["mouse_capture"])
        direct = [x for x in ("talk", "leg-right") if x in buttons]
        if not direct:
            direct = [control]
        report["mesh_hits"] = {}
        for id_ in direct:
            measured = _measure(
                page,
                advance,
                [id_],
                lambda id_=id_: _over_mesh(page, advance, id_),
                page.mouse.up,
                extent,
            )
            report["mesh_hits"][id_] = measured
            outcomes.append(measured)
        page.set_viewport_size({"width": 390, "height": 844})
        cdp = page.context.new_cdp_session(page)
        cdp.send("Emulation.setTouchEmulationEnabled", {"enabled": True, "maxTouchPoints": 5})
        ids = [id_ for id_ in ("arm-left", "leg-right") if id_ in buttons]
        ids += [id_ for id_ in buttons if id_ not in ids]
        ids = ids[:2]

        def fingers_down():
            points = []
            for index, id_ in enumerate(ids):
                x, y = _center(page, id_)
                points.append({"x": x, "y": y, "id": index + 1})
            cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": points})
            return {"buttons": ids, "css_px": [[p["x"], p["y"]] for p in points]}

        report["touch_cancel"] = _measure(
            page,
            advance,
            ids,
            fingers_down,
            lambda: cdp.send(
                "Input.dispatchTouchEvent", {"type": "touchCancel", "touchPoints": []}
            ),
            extent,
        )
        outcomes.append(report["touch_cancel"])
        page.evaluate("gestureObservation.fixed(false)")
        advance(page, 1.0)
        first = page.evaluate("gestureObservation.baseTrack()")
        advance(page, 0.25)
        last = page.evaluate("gestureObservation.baseTrack()")
        resumed = (
            first
            and last
            and base
            and first["id"] == last["id"] == base["id"]
            and abs(last["time"] - first["time"]) > 0.03
        )
        report["idle_recovery"] = {
            "before": base,
            "after": [first, last],
            "status": ("pass" if resumed else "review") if base else "not_applicable",
        }
        report["status"] = (
            "pass"
            if all(x["status"] == "pass" for x in outcomes) and (not base or resumed)
            else "review"
        )
        return report
    finally:
        if cdp:
            cdp.send("Emulation.setTouchEmulationEnabled", {"enabled": False})
            cdp.detach()
        if old_viewport:
            page.set_viewport_size(old_viewport)
        page.evaluate("gestureObservation.stop()")
