"""Paid image passes persist independently so that a rig retry never regenerates artwork."""

import asyncio
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .artprep.cleanup import clean_alpha_haze
from .artprep.expressions import expression_prompt
from .models.schemas import CharacterSpec

MACRO = [
    "blank clean light background, no character pixels",
    "back hair only, plain underpaint behind the skull, complete the long curtains BEHIND the shoulders, no painted bangs or crown highlights, include isolated animal tail if present, transparent",
    "entire clothed body, neck, arms and accessories BELOW the chin, no hair or head, transparent",
    "blank head skin with ears ending at the jaw outline, no neck or collar, all eyes, mouth and hair removed, transparent",
    "eyes, brows and mouth markings together, no skin, transparent",
    "front hair, side locks and headwear only, transparent",
]
MICRO = [
    "base skin and hairless featureless head, preserve neck and outfit",
    "only the two white sclerae, no lashes or irises, transparent",
    "only the two irises and pupils, no whites or eyelids, transparent",
    "all eyelash lines, eyebrows and closed mouth line only, no irises or skin, transparent",
    "hair, fringe and accessories, transparent",
]

HAIR_DETAIL = [
    "empty white background",
    "rear hair mass only: complete underside at the nape plus ALL long outer lengths hanging BEHIND shoulders. Fill occlusions, keep the upper part plain, inset behind the scalp. No fringe, front locks or repeated crown",
    "paired front side locks that actually cross the cheeks or chest, separate left and right strands with hidden roots. Exclude lengths behind the shoulders",
    "scalp and forehead bangs only, complete underneath the side locks, no duplicates of the longer sections",
    "head accessories or animal ears only if present, otherwise fully transparent",
    "animal tail only if present, retain its hidden root; otherwise fully transparent",
]
BODY_DETAIL = [
    "empty white background",
    "lower body including lower garments and legs if visible, preserve knees and feet",
    "main torso garment including collar with arms removed, extend hidden shoulder seams, exclude neck skin",
    "both arms including sleeves and hands in their exact original positions, each separate from the torso",
    "sleeveless outer garment, sash or waist accessory if present; otherwise fully transparent",
    "neck skin only, continue behind collar and under chin. No face, jaw outline, shirt or collar",
]
FULL_LIMBS = [
    "empty white background",
    (
        "only the leg on the VIEWER'S LEFT, including its shoe, stocking and fitted trouser leg if any. "
        "Continue the upper thigh up to the hip behind the outfit. No skirt, shirt, ribbon or free fabric"
    ),
    "only the leg on the VIEWER'S RIGHT, from hidden upper thigh to the complete shoe. Include fitted legwear. No skirt, shirt, ribbon or free fabric",
    "only the complete arm on the VIEWER'S LEFT, from the rounded shoulder under the collar to the fingertips. Include its own sleeve, cuffs, glove and hand",
    "only the complete arm on the VIEWER'S RIGHT, shoulder through fingertips with its own sleeve, glove and hand. No torso or free-hanging waist fabric",
    (
        "the remaining neck, torso, pelvis and costume, including bodice, shorts or skirt, free-hanging "
        "scarves, cloak, jewels and waist accessories. Inpaint normally covered fabric, remove ALL arm "
        "and leg pigment including skin, sleeves, hands and footwear. Keep the exact hem silhouette"
    ),
]
TORSO_DETAIL = [
    "empty white background",
    (
        "main lower garment from waistband to hem, including the pelvis covering and fitted shorts if "
        "present. Where overlapping panels hide cloth, paint the concealed base. Exclude the flowing "
        "scarves and detachable outer skirt panels assigned to layer five, no arms or legs"
    ),
    (
        "complete upper body from under the collar to the waist, including skin, main bodice, collar, "
        "and neckline; clean garment under every detachable jewel and clasp. Do not include neck above "
        "the collar, skirt, hanging fabric, arms, legs or dangling accessories"
    ),
    (
        "only the independent brooches and rigid costume ornaments actually visible on the torso, "
        "with the holes inside their design transparent. No cloth, no painted clothing seams. "
        "Fully transparent if absent"
    ),
    (
        "only free-hanging overskirt, cape, scarf or silk ribbons at the waist or shoulders. Complete their "
        "hidden roots; leave distinct ribbons disconnected as drawn, retain printed trim and original "
        "depth. No fitted garments or legs. Fully transparent if absent"
    ),
    (
        "only the neck, with its FULL cylindrical upper end continuing far underneath the jaw, up to "
        "earlobe height. At the top the neck is solid with a rounded cap. Keep the throat and skin "
        "intact when the head turns: no V cutout, projected dark jawline, collar, face, hair or jewellery. "
        "Fully transparent if absent"
    ),
]


def portrait_canvas(source):
    """Pad once to the supported 3:4 asset canvas without stretching or cropping the character."""
    art = source.convert("RGBA")
    w, h = art.size
    size = (max(w, (3 * h + 3) // 4), max(h, (4 * w + 2) // 3))
    if size[0] * size[1] > 16_000_000:
        art.thumbnail((2304, 3072), Image.Resampling.LANCZOS)
        w, h = art.size
        size = (max(w, (3 * h + 3) // 4), max(h, (4 * w + 2) // 3))
    result = Image.new("RGBA", size)
    result.alpha_composite(art, ((size[0] - w) // 2, (size[1] - h) // 2))
    return result


def has_isolated_border(art):
    """A portrait can touch the bottom edge, but a single transparent corner is insufficient."""
    alpha = np.asarray(art.getchannel("A"))
    if min(alpha.shape) < 2:
        return False
    edges = [alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]]
    return (
        sum(float((edge <= 32).mean()) >= 0.35 for edge in edges) >= 2
        and (np.concatenate(edges) <= 32).mean() >= 0.40
        and (alpha <= 32).mean() >= 0.035
        and (alpha > 128).any()
    )


def _save_preview(image, path):
    # Revision candidates can share their input checkpoints with the published project.
    # Replace the path, never truncate the file backing an earlier version's hard link.
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        image.save(tmp_path)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


async def prepare_generated(cfg, root, out, stage):
    from .assembly import assemble_character
    from .pipeline import write_json

    work = root / "work" / "generation"
    work.mkdir(parents=True, exist_ok=True)
    brief = json.loads((root / "agent_brief.json").read_text())
    design_path = root / "character_spec.json"
    design = (
        CharacterSpec.model_validate_json(design_path.read_bytes())
        if design_path.is_file()
        else None
    )
    if design:
        from .gesture_requests import performance_design

        design = performance_design(root, design)
    full_body = (design.framing if design else brief.get("mode")) == "full_body"
    legacy_frame = not design and all(
        (work / s).exists() for s in ("head.png", "canvas.png", "micro")
    )
    legacy_body = not design and (work / "body_detail").is_dir() and not (work / "limbs").is_dir()
    selected_art = design.art_provider if design else cfg.routing.character_art_provider
    context = (
        " Across all outputs preserve these existing details at their original positions, only "
        "when they are visible in the supplied plate: " + "; ".join(design.dynamic_elements)
        if design and design.dynamic_elements
        else ""
    )

    def requested(plates):
        return [plates[0] + context, *plates[1:]]

    from .providers import provider_for

    provider = provider_for(cfg, work / "usage")

    def route(name):
        return provider

    async def cached(name, operation):
        from .artprep.pass_cache import locked_artwork

        checkpoint = work / name
        if checkpoint.is_dir():
            return checkpoint
        async with locked_artwork(checkpoint):
            if checkpoint.is_dir():
                return checkpoint
            with tempfile.TemporaryDirectory(dir=work) as tmp:
                dest = Path(tmp) / "pass"
                dest.mkdir()
                artifacts = await operation(dest)
                if not isinstance(artifacts, list):
                    artifacts = [artifacts]
                write_json(dest / "usage.json", [a.cost.model_dump() for a in artifacts if a.cost])
                os.rename(dest, checkpoint)
        return checkpoint

    stage("准备角色原画")
    if (root / "input.png").exists():
        original = root / "input.png"
    else:
        prompt = (
            "Draw one front-facing symmetrical anime Live2D-ready character, upright, arms apart, "
            "open eyes, closed mouth, soft flat light, no cast shadow, isolated on transparent background. "
            + brief["mode"]
            + " composition. Character design: "
            + brief["character_prompt"]
        )
        char = await cached(
            "original",
            lambda dest: route(selected_art).generate_transparent_character(
                prompt, dest / "art.png"
            ),
        )
        original = char / "art.png"
    with Image.open(original) as im:
        art = im.convert("RGBA")
        if not has_isolated_border(art):
            stage("分离角色与背景")

            async def isolate(dest):
                return await provider.isolate_character(original, dest / "isolated.png")

            matte = await cached("matte", isolate)
            with Image.open(matte / "isolated.png") as isolated:
                art = isolated.convert("RGBA")
                if not has_isolated_border(art):
                    raise ValueError("抠图结果四周仍含背景，请检查 matte 检查点")
    if (
        cfg.routing.scene_background_mode != "none"
        and brief.get("scene_prompt")
        and not (root / "scene_layers/background.png").exists()
    ):
        stage("生成独立壁纸背景")
        scene = await cached(
            "scene",
            lambda dest: route(selected_art).generate_scene(
                brief["scene_prompt"], dest / "scene.png"
            ),
        )
        (root / "scene_layers").mkdir(exist_ok=True)
        shutil.copyfile(scene / "scene.png", root / "scene_layers/background.png")
    padded = portrait_canvas(art)
    _save_preview(padded, work / "reference.png")
    white = Image.new("RGB", padded.size, "white")
    white.paste(padded, mask=padded.getchannel("A"))
    _save_preview(white, work / "macro_input.png")
    stage("全身语义拆层")
    detail_provider = route(cfg.routing.layer_decomp_provider)
    macro = await cached(
        "macro",
        lambda dest: detail_provider.decompose_layers(
            work / "macro_input.png", requested(MACRO), dest, "layer", optional_indices={1, 5}
        ),
    )
    with Image.open(macro / "layer3.png") as im:
        # Express the facial crop in the macro output's coordinate system.
        macro_width, macro_height = im.size
        face = Image.fromarray(clean_alpha_haze(np.array(im.convert("RGBA")))).getbbox()
    if not face:
        raise ValueError("没有定位到脸部，请检查全身拆层结果")
    l, t, r, b = face
    side = max(64, round(max(r - l, b - t) * 1.85))
    cx, cy = (l + r) // 2, (t + b) // 2
    # Crop from the approved plate at its native density. A full-body face is already small
    # enough that downsampling to the macro service's output first loses pupil brushwork.
    if legacy_frame:
        with Image.open(work / "canvas.png") as previous:
            canvas_size = previous.size
    else:
        canvas_size = padded.size
    sx, sy = canvas_size[0] / macro_width, canvas_size[1] / macro_height
    native_side = max(1, round(side * min(sx, sy)))
    l, t = round((cx - side // 2) * sx), round((cy - side // 2) * sy)
    rect = (l, t, native_side)
    if not legacy_frame:
        _save_preview(padded.crop((l, t, l + native_side, t + native_side)), work / "head.png")
        _save_preview(padded, work / "canvas.png")

    async def detail(name, indices, spec, *, source=None, optional=None):
        async def generate(dest):
            src = source or macro
            with Image.open(src / f"layer{indices[0]}.png") as first:
                plate = first.convert("RGBA")
            for index in indices[1:]:
                with Image.open(src / f"layer{index}.png") as layer:
                    plate.alpha_composite(layer.convert("RGBA"))
            white = Image.new("RGB", plate.size, "white")
            white.paste(plate, mask=plate.getchannel("A"))
            input_path = dest / "input.png"
            white.save(input_path)
            return await detail_provider.decompose_layers(
                input_path,
                requested(spec),
                dest,
                "layer",
                optional_indices=({1, 3, 4, 5} if optional is None else optional),
            )

        return await cached(name, generate)

    async def body():
        if full_body and not legacy_body:
            limbs = await detail("limbs", (2,), FULL_LIMBS, optional=set())
            torso = await detail("torso_detail", (5,), TORSO_DETAIL, source=limbs)
            return torso, limbs
        return await detail("body_detail", (2,), BODY_DETAIL), None

    variants = design.expressions if design else []

    async def expression_texture(name):
        return await cached(
            "expression_" + name,
            lambda dest: route(cfg.routing.expression_provider).edit_expression(
                work / "head.png",
                expression_prompt(name),
                dest / "expression.png",
            ),
        )

    stage("精拆头发、服装、五官与表情差分")
    # Each completed pass is checkpointed even if its sibling fails.
    results = await asyncio.gather(
        cached(
            "micro",
            lambda dest: detail_provider.decompose_layers(
                work / "head.png", MICRO, dest, "layer", optional_indices={4}
            ),
        ),
        cached(
            "expression",
            lambda dest: route(cfg.routing.expression_provider).edit_expression(
                work / "head.png",
                "Identical pixel-registered head crop. Close BOTH eyes into clean smiling eyelash arcs and open mouth in an Ah, showing cavity and tongue. Preserve all other pixels, pose, scale, costume, hair and alpha.",
                dest / "expression.png",
            ),
        ),
        detail("hair_detail", (1, 5), HAIR_DETAIL, optional={1, 2, 3, 4, 5}),
        body(),
        *(expression_texture(name) for name in variants),
        return_exceptions=True,
    )
    for result in results:
        if isinstance(result, BaseException):
            raise result
    micro, expression, hair_detail, (body_detail, limb_detail), *painted = results
    sleeve_drapes = rear_curtains = upper_torso_art = None
    if full_body and limb_detail is not None:
        from .artprep.rear_curtains import prepare_rear_curtains
        from .artprep.sleeve_drapes import prepare_sleeve_pass

        if design and design.motion_profile == "dancer":
            from .artprep.accent_hair import prepare_accent_hair

            sleeve_drapes, rear_curtains, _accent = await asyncio.gather(
                prepare_sleeve_pass(detail_provider, limb_detail, work),
                prepare_rear_curtains(detail_provider, hair_detail, work),
                prepare_accent_hair(detail_provider, work),
            )
        else:
            sleeve_drapes = await prepare_sleeve_pass(detail_provider, limb_detail, work)
        from .artprep.upper_torso import prepare_upper_torso

        upper_torso_art = await prepare_upper_torso(
            provider, work, limb_detail, body_detail, sleeve_drapes
        )
    stage("提取双侧眼部和口型")
    assemble_character(
        out,
        work / "canvas.png",
        work / "head.png",
        [macro / f"layer{i}.png" for i in range(6)],
        [micro / f"layer{i}.png" for i in range(5)],
        expression / "expression.png",
        rect,
        name=brief.get("title") or root.name,
        hair_detail=hair_detail,
        body_detail=body_detail,
        limb_detail=limb_detail,
        sleeve_drapes=sleeve_drapes,
        upper_torso_art=upper_torso_art,
        rear_curtains=rear_curtains,
        expression_art={
            name: path / "expression.png" for name, path in zip(variants, painted, strict=True)
        },
        neck_art=(work / "art_refinements" / "neck.png")
        if (work / "art_refinements" / "neck.png").is_file()
        else None,
        cut_recipe=work / "layer_cuts.json" if (work / "layer_cuts.json").is_file() else None,
    )
    shutil.copyfile(original, out / "character_original.png")
    from .artprep.eye_paint import restore_eye_paint

    guides = None
    if design and design.art_style_preset == "pseudo_3d_painterly":
        from .artprep.face_finish import (
            needs_face_finish,
            prepare_face_finish,
            refine_fringe_edges,
            restore_face_finish,
        )

        manifest = out / "layout_manifest.json"
        if needs_face_finish(manifest):
            stage("补齐额心细饰、碎发与眼妆")
            guides = await prepare_face_finish(provider, work / "head.png", work)
        finish = restore_face_finish(manifest, plates=guides, head_box=rect)
        if guides:
            restore_eye_paint(
                manifest, guides, rect, closed_expression=expression / "expression.png"
            )
            fringe = refine_fringe_edges(manifest)
            if fringe:
                finish["fringe_edge_pixels"] = fringe
        if finish:
            write_json(out / "face-finish.json", finish)
    if not guides:
        restore_eye_paint(
            out / "layout_manifest.json",
            None,
            rect,
            bare_face=micro / "layer0.png",
            foreground=micro / "layer4.png",
            closed_expression=expression / "expression.png",
        )
    from .artprep.sheer_paint import restore_sheer_paint

    changed = restore_sheer_paint(out / "layout_manifest.json")
    if changed:
        proof = out / "source-paint.json"
        evidence = json.loads(proof.read_bytes()) if proof.is_file() else {}
        evidence["exposed_translucent_pixels"] = changed
        write_json(proof, evidence)
    if sleeve_drapes:
        from .artprep.fabric_optics import register_fabric_over_hair

        overlaps = register_fabric_over_hair(out / "layout_manifest.json")
        if overlaps:
            proof = out / "source-paint.json"
            evidence = json.loads(proof.read_bytes()) if proof.is_file() else {}
            evidence["translucent_fabric_over_hair"] = overlaps
            write_json(proof, evidence)
    if rear_curtains:
        from .artprep.fabric_optics import register_exposed_hair

        hair_exposure = register_exposed_hair(out / "layout_manifest.json")
        if hair_exposure:
            proof = out / "source-paint.json"
            evidence = json.loads(proof.read_bytes()) if proof.is_file() else {}
            evidence["registered_hair_coverage"] = hair_exposure
            write_json(proof, evidence)
    if sleeve_drapes:
        from .artprep.drapery_ownership import needs_waist_guides, repair_drapery_ownership
        from .artprep.waist_silk import prepare_waist_guides

        manifest = out / "layout_manifest.json"
        waist_guides = None
        if needs_waist_guides(manifest):
            stage("沿两个挂点复核交叉丝绸与绣花归属")
            waist_guides = await prepare_waist_guides(
                detail_provider, body_detail / "layer4.png", work
            )
        repair_drapery_ownership(manifest, sleeve_guides=sleeve_drapes, waist_guides=waist_guides)
    if design and getattr(design, "pose_packs", []):
        from .artprep.pose_packs import install_fan, prepare_fan_art

        if "hand_fan" in design.pose_packs:
            stage("绘制执扇替换件并配准扇骨铰点")
            fan_art = await prepare_fan_art(provider, padded, work)
            install_fan(out / "layout_manifest.json", fan_art)
    if design and design.arm_gestures:
        from .artprep.arm_gestures import append_arm_gesture, prepare_arm_gesture

        for gesture in design.arm_gestures:
            stage("绘制替换手势 · " + gesture.label)
            folder = await prepare_arm_gesture(provider, padded, work, gesture)
            append_arm_gesture(out / "layout_manifest.json", folder, gesture)
    stance = work / "art_refinements" / "stance"
    if (stance / "stance.json").is_file():
        from .artprep.stance import apply_leg_art

        stage("将经审片的局部腿部改画与原膝、脚踝重新配准")
        apply_leg_art(out / "layout_manifest.json", stance)
    return out / "layout_manifest.json"
