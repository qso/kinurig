"""Inspect authored hand switches and movement in the delivered P2L and Cubism binaries."""

import base64
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageChops

from ..cubism_view.runtime import prepare_runtime
from .review import _chart, _renderer


def measure_arm_gesture(web, vtube, pack, fan, output):
    script = Path(__file__).with_name("arm_gesture.js").read_text()
    args = {"pack": pack, "fan": fan}
    shots = [
        ("Neutral", {}),
        ("Invitation", {pack["pose"]: 1}),
        ("Wrist", {pack["pose"]: 1, pack["wrist"]: 1}),
    ]
    if fan:
        shots.append(("Both hands", {pack["pose"]: 1, fan["pose"]: 1, fan["opening"]: 1}))
    frames = []
    with _renderer(web) as (page, sha):
        p2l = page.evaluate(script, {**args, "native": False})
        for label, values in shots:
            encoded = page.evaluate("v=>capturePose(v)", values)
            frames.append(
                (label, Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGBA"))
            )
        first = frames[0][1].convert("RGB")
        region = None
        for _, im in frames[1:]:
            changed = (
                ImageChops.difference(first, im.convert("RGB"))
                .convert("L")
                .point(lambda n: 255 if n > 22 else 0)
            )
            region = changed if region is None else ImageChops.lighter(region, changed)
        if region and (box := region.getbbox()):
            x, y, right, bottom = box
            gap = round(max(right - x, bottom - y) * 0.09)
            box = (
                max(0, x - gap),
                max(0, y - gap),
                min(first.width, right + gap),
                min(first.height, bottom + gap),
            )
            frames = [(label, img.crop(box)) for label, img in frames]
        _chart([("Arm gesture", frames)], output)
        result = {"model_sha256": sha, "web": p2l}
        if vtube:
            refs = json.loads((vtube / "character.model3.json").read_bytes())["FileReferences"]
            expressions = {
                item["File"]
                for item in refs.get("Expressions", [])
                if any(
                    v.get("Id") == pack["pose"] and v["Value"] > 0.9
                    for v in json.loads((vtube / item["File"]).read_bytes()).get("Parameters", [])
                )
            }
            motions = [
                item["File"]
                for group in refs.get("Motions", {}).values()
                for item in group
                if {
                    v.get("Id")
                    for v in json.loads((vtube / item["File"]).read_bytes()).get("Curves", [])
                }
                >= {pack["pose"], pack["wrist"]}
            ]
            if len(motions) != 1:
                raise ValueError("替换手势缺少对应的独立腕部动作")
            moc = vtube / refs["Moc"]
            page.route(
                "**/qa-arm.moc3",
                lambda route: route.fulfill(path=moc, content_type="application/octet-stream"),
            )
            page.route(
                "**/qa-arm.motion3.json", lambda route: route.fulfill(path=vtube / motions[0])
            )
            with TemporaryDirectory() as tmp:
                sdk = Path(tmp) / "sdk"
                prepare_runtime(sdk)
                page.add_script_tag(path=str(sdk / "core.js"))
                page.wait_for_function("window.Live2DCubismCore?.Version?.csmGetVersion() > 0")
                page.add_script_tag(path=str(sdk / "framework.js"))
                result["cubism"] = page.evaluate(script, {**args, "native": True})
            with moc.open("rb") as src:
                result["moc_sha256"] = hashlib.file_digest(src, "sha256").hexdigest()
            vts = json.loads((vtube / "character.vtube.json").read_bytes())
            hooks = [
                h
                for h in vts.get("Hotkeys", [])
                if h.get("Action") == "ToggleExpression" and h.get("File") in expressions
            ]
            result["cubism"]["checks"]["exported_expression"] = bool(expressions)
            if pack.get("key"):
                result["cubism"]["checks"]["expression_hotkey"] = any(
                    h.get("Triggers", {}).get("Trigger1") == pack["key"] for h in hooks
                )
    result["status"] = (
        "pass"
        if all(v for k in ("web", "cubism") if k in result for v in result[k]["checks"].values())
        else "review"
    )
    return result
