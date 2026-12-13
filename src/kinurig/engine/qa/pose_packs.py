"""Rehearse the shipped pose on P2L WASM and the independent native Cubism MOC3."""

import base64
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageChops

from ..cubism_view.runtime import prepare_runtime
from ..models.schemas import LayoutManifest
from .review import _chart, _focus, _renderer


def _match_pose_targets(source, live_neutral, live_open):
    """Compare pixels that the independent artist's pose changed in each hand/prop region."""
    manifest = json.loads((source / "layout_manifest.json").read_bytes())
    packet = json.loads((source / "pose-packs.json").read_bytes())["packs"]["hand_fan"]
    rows = {layer["id"]: layer for layer in manifest["layers"] if layer.get("id")}
    reference = next(layer for layer in manifest["layers"] if layer.get("reference"))
    width, height = (manifest["canvas"][key] for key in ("width", "height"))
    scale = min(1, 800 / max(width, height))
    size = (round(width * scale), round(height * scale))

    def composited(image):
        img = image.convert("RGBA").resize(size, Image.Resampling.LANCZOS)
        background = Image.new("RGB", size, (128, 128, 128))
        background.paste(img, mask=img.getchannel("A"))
        return cv2.GaussianBlur(np.asarray(background).astype(np.float32), (3, 3), 0.7)

    with Image.open(source / reference["image"]["path"]) as original:
        base = composited(original)
    with Image.open(source / "fan-pose-reference.png") as target:
        desired = composited(target)
    before, after = composited(live_neutral), composited(live_open)
    changed = np.abs(desired - base).mean(axis=2) > 27
    _, cy, _, edge = packet["target_crop"]
    changed[: round(cy * scale)] = False
    changed[round(edge * scale) :] = False
    old_distance = np.abs(before - desired).mean(axis=2)
    new_distance = np.abs(after - desired).mean(axis=2)

    def paint_mask(layer_id, distal=False):
        row = rows[layer_id]
        rect = row["rect"]
        x, y = round(rect["left"] * scale), round(rect["top"] * scale)
        w, h = (max(1, round(rect[key] * scale)) for key in ("width", "height"))
        with Image.open(source / row["image"]["path"]) as image:
            rgba = np.asarray(
                image.convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)
            ).astype(np.int16)
        mask = rgba[..., 3] > 92
        if distal:
            # A neutral lowered hand can be gloved, painted, or any skin colour. Isolate
            # the distal quarter of its solid arm and exclude knee-length trailing chiffon.
            solid = rgba[..., 3] > 165
            ys = np.nonzero(solid if solid.any() else mask)[0]
            extent = min(ys.max() - ys.min(), size[1] * 0.43)
            rows_y = np.arange(h)[:, None] - ys.min()
            mask &= (rows_y >= extent * 0.74) & (rows_y <= extent)
        canvas = Image.new("L", size)
        canvas.paste(Image.fromarray(mask), (x, y))
        return np.asarray(canvas) > 0

    fan = np.logical_or.reduce([paint_mask(b["layer"]) for b in packet["blades"]])
    zones = {
        "new_fan": fan,
        "gripping_fingers": paint_mask(packet["hand"]),
        "vacated_neutral_hand": paint_mask(packet["neutral"][0], distal=True),
    }
    if packet.get("foreground_arm"):
        zones["forearm_crossings"] = np.logical_or.reduce(
            [paint_mask(key) for key in packet["foreground_arm"]]
        )
    result = {}
    for name, zone in zones.items():
        selected = changed & zone
        count = int(selected.sum())
        result[name] = {
            "changed_reference_pixels": count,
            "closer_to_posed_paint_fraction": round(
                float(np.mean(new_distance[selected] < old_distance[selected] - 2)), 3
            )
            if count
            else None,
        }
    silk = {}
    for drape in packet.get("shoulder_silk", []):
        if not drape["shared"]:
            continue
        key = drape["layer"]
        rect = rows[key]["rect"]
        free = paint_mask(key)
        free[: round((rect["top"] + rect["height"] * 0.5) * scale)] = False
        free[round(edge * scale) :] = False
        # The artist keeps the open chiffon in the same place below her wrist. At that
        # depth a replacement must retain its colour and holes through the pose change.
        unchanged = np.abs(desired - base).mean(axis=2) < 16
        selected = free & unchanged
        count = int(selected.sum())
        silk[key] = {
            "visible_stationary_reference_pixels": count,
            "visually_retained_fraction": round(
                float(np.mean(np.abs(after - before).mean(axis=2)[selected] < 21)), 3
            )
            if count
            else None,
        }
    return result, silk


def measure_pose_pack(web, vtube, pack, photo, source=None):
    read = Path(__file__).with_name("pose_geometry.js").read_text().strip().rstrip(";")
    with _renderer(web) as (page, digest):
        p2l = page.evaluate(read, {"pack": pack, "native": False})
        frames = []
        for label, values in [
            ("Neutral", {}),
            ("Held, folded", {pack["pose"]: 1, pack["opening"]: 0}),
            ("Half open", {pack["pose"]: 1, pack["opening"]: 0.5}),
            ("Open", {pack["pose"]: 1, pack["opening"]: 1}),
        ]:
            encoded = page.evaluate("v=>capturePose(v)", values)
            with Image.open(io.BytesIO(base64.b64decode(encoded))) as picture:
                frames.append((label, picture.convert("RGBA")))
        # Focus the shared crop on what visibly changed. Preserve the hand, shoulder and full fan.
        a, b = frames[0][1], frames[-1][1]
        target_exists = bool(source and (source / "fan-pose-reference.png").is_file())
        if source and not target_exists:
            p2l["checks"]["independent_painted_pose_available"] = False
        if target_exists:
            proof, silk = _match_pose_targets(source, a, b)
            p2l["painted_pose_ground_truth"] = proof
            p2l["checks"]["new_fan_and_hand_visible_old_hand_withdrawn"] = all(
                row["changed_reference_pixels"] >= 12
                and row["closer_to_posed_paint_fraction"] >= 0.55
                for row in proof.values()
            )
            if silk:
                p2l["painted_drape_continuity"] = silk
                p2l["checks"]["retained_shoulder_silk"] = all(
                    row["visible_stationary_reference_pixels"] >= 30
                    and row["visually_retained_fraction"] >= 0.85
                    for row in silk.values()
                )
        delta = (
            ImageChops.difference(a.convert("RGB"), b.convert("RGB"))
            .convert("L")
            .point(lambda v: 255 if v > 22 else 0)
            .getbbox()
        )
        overview = frames
        if delta:
            x, y, r, t = delta
            gap = round(max(r - x, t - y) * 0.09)
            box = (max(0, x - gap), max(0, y - gap), min(a.width, r + gap), min(a.height, t + gap))
            overview = [(n, im.crop(box)) for n, im in frames]
        sheet = [("Fan pose", overview)]
        if target_exists:
            layout = LayoutManifest.model_validate_json(
                (source / "layout_manifest.json").read_bytes()
            )
            packet = json.loads((source / "pose-packs.json").read_bytes())["packs"]["hand_fan"]
            bounds = _focus(layout, [packet["hand"], *(b["layer"] for b in packet["blades"])], 0.12)
            factor = (a.width / layout.canvas.width, a.height / layout.canvas.height)
            grip_box = tuple(round(v * factor[i % 2]) for i, v in enumerate(bounds))
            with Image.open(source / "fan-pose-reference.png") as ref:
                desired = ref.convert("RGBA").resize(a.size, Image.Resampling.LANCZOS)
            detail = [("Painted target", desired.crop(grip_box))]
            detail.extend((name, picture.crop(grip_box)) for name, picture in frames[1:])
            sheet.append(("Grip", detail))
        if pack.get("glint_meshes"):
            samples = page.evaluate(
                """pack => {
                  const p = posePackPlayer(), canvas = document.querySelector('canvas');
                  p.play(null); p.setAdvanced(0);
                  for (const q of p.parameterRanges()) p.setParameter(q.id,q.default);
                  p.setParameter(pack.pose,1); p.setParameter(pack.opening,1);
                  const count=pack.glint_meshes.length;
                  return [0,1/(count+1),.5,count/(count+1)].map(v=>{
                    p.setParameter(pack.glint_parameter,v); p.rt.p2l_evaluate(p.rig); p.draw();
                    return canvas.toDataURL('image/png').split(',')[1];
                  });
                }""",
                pack,
            )
            full = [
                Image.open(io.BytesIO(base64.b64decode(sample))).convert("RGBA")
                for sample in samples
            ]
            bg = Image.new("RGBA", full[0].size, (128, 128, 128, 255))
            light = [
                np.asarray(Image.alpha_composite(bg, im).convert("RGB")).astype(np.int16)
                for im in full
            ]
            differences = [np.maximum((im - light[0]).mean(axis=2), 0) for im in light[1:]]
            void = np.asarray(full[0].getchannel("A")) < 12
            metrics = [
                {
                    "pixels_brightened": int((v > 4).sum()),
                    "peak_luma_increase": round(float(v.max()), 2),
                    "outside_original_silhouette": int(((v > 4) & void).sum()),
                }
                for v in differences
            ]
            p2l["gilt"]["rendered_light"] = metrics
            p2l["checks"]["visible_glint_in_rendered_pixels"] = all(
                row["pixels_brightened"] >= 4 and row["peak_luma_increase"] > 12 for row in metrics
            )
            p2l["checks"]["glint_within_original_silhouette"] = all(
                row["outside_original_silhouette"] <= max(2, row["pixels_brightened"] * 0.03)
                for row in metrics
            )
            if target_exists:
                grip = next(layer for layer in layout.layers if layer.id == packet["hand"])
                rect = grip.rect
                sx, sy = full[0].width / layout.canvas.width, full[0].height / layout.canvas.height
                matte = Image.new("L", full[0].size)
                with Image.open(source / grip.image.path) as hand:
                    alpha = (
                        hand.convert("RGBA")
                        .getchannel("A")
                        .resize(
                            (round(rect.width * sx), round(rect.height * sy)),
                            Image.Resampling.LANCZOS,
                        )
                    )
                matte.paste(alpha, (round(rect.left * sx), round(rect.top * sy)))
                interior = (
                    cv2.erode((np.asarray(matte) > 235).astype(np.uint8), np.ones((5, 5), np.uint8))
                    > 0
                )
                covered = [int(((v > 4) & interior).sum()) for v in differences]
                p2l["gilt"]["light_on_opaque_hand_pixels"] = covered
                p2l["checks"]["glint_behind_gripping_fingers"] = not any(covered)
            union = np.maximum.reduce(differences)
            iy, ix = np.nonzero(union > 4)
            if len(iy):
                gap = max(6, round((ix.max() - ix.min()) * 0.24))
                bounds = (
                    max(0, int(ix.min()) - gap),
                    max(0, int(iy.min()) - gap),
                    min(full[0].width, int(ix.max()) + gap + 1),
                    min(full[0].height, int(iy.max()) + gap + 1),
                )
                sheet.append(
                    (
                        "Gilt",
                        [
                            (label, im.crop(bounds))
                            for label, im in zip(
                                ("Still", "First rib", "Centre rib", "Last rib"), full, strict=True
                            )
                        ],
                    )
                )
        _chart(sheet, photo)
        evidence = {"model_sha256": digest, "web": p2l}
        if target_exists:
            with (source / "fan-pose-reference.png").open("rb") as target:
                evidence["pose_target_sha256"] = hashlib.file_digest(target, "sha256").hexdigest()
        if vtube:
            refs = json.loads((vtube / "character.model3.json").read_bytes())["FileReferences"]
            native_path = vtube / refs["Moc"]
            page.route(
                "**/qa-character.moc3",
                lambda route: route.fulfill(
                    path=native_path, content_type="application/octet-stream"
                ),
            )
            hotkeys = json.loads((vtube / "character.vtube.json").read_bytes()).get("Hotkeys", [])
            triggers = {h.get("Triggers", {}).get("Trigger1"): h.get("File") for h in hotkeys}
            expressions = {
                e["File"]
                for e in refs.get("Expressions", [])
                if any(
                    p["Id"] == pack["pose"] and p["Value"] > 0.9
                    for p in json.loads((vtube / e["File"]).read_bytes()).get("Parameters", [])
                )
            }
            motions = {
                e["File"]
                for ms in refs.get("Motions", {}).values()
                for e in ms
                if {c["Id"] for c in json.loads((vtube / e["File"]).read_bytes()).get("Curves", [])}
                >= {pack["pose"], pack["opening"]}
            }
            if len(motions) != 1:
                raise ValueError("VTS 包需要一项可播放的展扇动作")
            flourish_path = vtube / next(iter(motions))
            page.route(
                "**/qa-flourish.motion3.json", lambda route: route.fulfill(path=flourish_path)
            )
            with TemporaryDirectory() as tmp:
                sdk = Path(tmp) / "sdk"
                prepare_runtime(sdk)
                page.add_script_tag(path=str(sdk / "core.js"))
                page.wait_for_function("window.Live2DCubismCore?.Version?.csmGetVersion() > 0")
                page.add_script_tag(path=str(sdk / "framework.js"))
                evidence["cubism"] = page.evaluate(
                    read, {"pack": pack, "native": True, "pinFraction": p2l.get("pin_fraction")}
                )
            with native_path.open("rb") as f:
                evidence["moc_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
            evidence["cubism"]["motion"] = flourish_path.name
            evidence["cubism"]["checks"]["F_pose_and_G_flourish"] = (
                triggers.get("F") in expressions and triggers.get("G") in motions
            )
    checks = [
        check
        for engine in ("web", "cubism")
        if engine in evidence
        for check in evidence[engine]["checks"].values()
    ]
    evidence["status"] = "pass" if all(checks) else "review"
    return evidence
