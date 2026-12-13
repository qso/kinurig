"""Assemble registered macro and facial passes into a high-density character layout."""

import json
import shutil

import numpy as np
from PIL import Image

from .artprep.anatomy import (
    add_detailed_body,
    add_full_body,
    add_head_ornaments,
    add_pair,
    hair_in_front_of_clothes,
    inset_crown,
    locks_behind_shoulders,
    read_pass,
    remove_repeated_locks,
    retain_visible_paint,
    separate_ear_drops,
    split_jaw,
)
from .artprep.cleanup import clean_alpha_haze
from .artprep.expressions import add_expression_art
from .artprep.eyes_mouth import (
    align_and_detint_variant,
    clean_iris_remove_lashes,
    complete_sclera,
    dense_closed_lip,
    extract_closed_lid,
    extract_open_mouth_parts,
    facial_texture_on_canvas,
    open_mouth_roi,
    register_open_eye,
    restore_nose_paint,
    separate_catchlight,
    source_brow,
    source_lip_paint,
)
from .artprep.face_volume import separate_nose
from .artprep.joints import clean_cast_shadows, complete_neck
from .artprep.lips import split_painted_lips, trim_inner_mouth
from .artprep.part_plan import load_plan, portable_plan, propose_parts
from .artprep.registered_cuts import (
    apply_registered_cuts,
    decoration_footprints,
)
from .artprep.source_paint import (
    head_underpaint_mask,
    restore_source_surfaces,
    verify_hair_under_earwear,
)
from .artprep.split_lr import split_bilateral_layer, split_facial_lineart
from .models.schemas import LayoutManifest
from .packaging.layout_manifest import write_layout_manifest
from .qa.split_fidelity import compare_paint


def standard_materials(
    add,
    *,
    macro,
    hair,
    body,
    size,
    center,
    neck,
    rear,
    locks,
    crown,
    limbs=None,
    source=None,
    face_box=None,
    outer_locks=None,
    face_skin=None,
    neck_art=None,
    rear_curtains=(),
    sleeve_drapes=None,
    upper_torso_art=None,
    material_evidence=None,
):
    tail = read_pass(hair, 5, size) if (hair / "layer5.png").exists() else None
    if tail is not None and tail[..., 3].any():
        add("tail", tail, "tail", "Body/Tail")
    if (body / "layer5.png").exists():
        neck_plate = read_pass(body, 5, size)
        if neck_plate[..., 3].any():
            neck = (
                complete_neck(neck_plate, face_skin, neck_art)
                if limbs is not None and face_skin is not None
                else neck_plate
            )
    if rear[..., 3].any():
        backing = inset_crown(rear, crown) if crown[..., 3].any() else rear
        if backing[..., 3].any():
            add("underhair", backing, "hair back", "Hair/Rear")
    for suffix, side, curtain in zip(("r", "l"), ("right", "left"), rear_curtains):
        add("back_wave_" + suffix, curtain, "hair back side " + side, "Hair/Rear/SwingHair")
    if limbs is not None:
        accent = hair.parent / "art_refinements" / "accent_hair" / "plated"
        if accent.is_dir():
            from .artprep.accent_hair import registered_tresses

            for row in registered_tresses(accent, hair.parent, size):
                add(*row)
    if outer_locks is not None:
        add_pair(add, "outer_hair", outer_locks, "hair back side", "Hair/Rear/Outer", center)
    if limbs is not None and face_skin is not None:
        from .artprep.upper_torso import recover_torso

        recovered = recover_torso(
            macro(2), face_skin, body, limbs, sleeve_drapes, upper_torso_art, reference=source
        )
        if recovered is not None:
            throat, collarbones, proof = recovered
            if throat[..., 3].any():
                neck = throat
            if collarbones[..., 3].any():
                add("upper_torso_skin", collarbones, "top", "Body/Shoulders")
            if material_evidence is not None:
                material_evidence["exposed_collarbones"] = proof
    if neck is not None and neck[..., 3].any():
        add("neck", neck, "neck", "Body/Neck")
    if limbs is None:
        add_detailed_body(add, body, size, center)
    else:
        add_full_body(
            add,
            body,
            limbs,
            size,
            center,
            source,
            sleeve_drapes=sleeve_drapes,
            body_parent=macro(2)
            if sleeve_drapes or (body.parent / "art_refinements/garment.json").is_file()
            else None,
        )

    def accessories():
        if (hair / "layer4.png").exists():
            plate = read_pass(hair, 4, size, semantic_tag="jewellery")
            if limbs is not None:
                add_head_ornaments(add, plate, face_box)
            else:
                add_pair(add, "ornament", plate, "headwear", "Head/Accessories", center)

    return lambda: None, accessories


def assemble_character(
    out,
    original_path,
    head_path,
    macro_paths,
    micro_paths,
    expression_path,
    crop,
    *,
    hair_detail,
    body_detail,
    materials=None,
    name="Character",
    cut_recipe=None,
    limb_detail=None,
    expression_art=None,
    neck_art=None,
    rear_curtains=None,
    sleeve_drapes=None,
    upper_torso_art=None,
):
    def read(path):
        with Image.open(path) as im:
            return np.array(im.convert("RGBA"))

    (out / "parts").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(original_path, out / "original.png")
    original = read(original_path)
    micro_size = read(micro_paths[1]).shape[0]
    h, w = original.shape[:2]
    layers = [
        {
            "name": "Original",
            "image": {"path": "original.png", "width": w, "height": h},
            "rect": {"left": 0, "top": 0, "width": w, "height": h},
            "reference": True,
            "visible": False,
        }
    ]

    def add(name, rgba, tags, group, micro=False, *, label=None):
        image = Image.fromarray(rgba)
        box = image.getbbox()
        if not box:
            raise ValueError(f"Missing pixels in layer {name}")
        if micro:
            part, (left, top, width, height) = facial_texture_on_canvas(image, box, crop)
        else:
            part = image.crop(box)
            left, top = box[:2]
            width, height = part.size
        file = f"parts/{name}.png"
        part.save(out / file)
        layers.append(
            {
                "id": name,
                "name": label or name,
                "tags": tags.split(),
                "group": group,
                "image": {"path": file, "width": part.width, "height": part.height},
                "rect": {
                    "left": left,
                    "top": top,
                    "width": width,
                    "height": height,
                },
            }
        )

    def macro(i):
        with Image.open(macro_paths[i]) as image:
            image = image.convert("RGBA")
            if image.size != (w, h):
                if abs(image.width / image.height - w / h) > 0.012:
                    raise ValueError("全身拆层宽高比与原画不符，需重新配准")
                image = image.resize((w, h), Image.Resampling.LANCZOS)
            return clean_alpha_haze(np.array(image))

    size = (w, h)
    rear, locks, crown = (
        read_pass(hair_detail, i, size, semantic_tag="hair_fibres") for i in (1, 2, 3)
    )
    skin_plate = macro(3)
    ear_drops = []
    if limb_detail is not None:
        skin_plate, ear_drops = separate_ear_drops(skin_plate)
    face, neck = split_jaw(skin_plate)
    head_box = Image.fromarray(face).getbbox()
    center_x = (head_box[0] + head_box[2]) / 2
    body_plate = macro(2)
    over_shoulder = np.zeros_like(rear)
    outer_locks = None
    if materials is None:
        import cv2

        rear, over_shoulder = hair_in_front_of_clothes(rear, original, body_plate, head_box)
        crown = remove_repeated_locks(crown, locks)
        with Image.open(macro_paths[2]) as material:
            native = material.size
            if native == size:
                locks, outer_locks = locks_behind_shoulders(locks, original, body_plate, head_box)
            else:
                # Decide which material occludes the other at the segmentation's native
                # sampling grid. Upsampling antialiased edges first changes the vote.
                xscale, yscale = native[0] / w, native[1] / h
                native_face = tuple(
                    round(v * s)
                    for v, s in zip(head_box, (xscale, yscale, xscale, yscale), strict=True)
                )
                _, far = locks_behind_shoulders(
                    read_pass(hair_detail, 2, native, semantic_tag="hair_fibres"),
                    np.array(Image.fromarray(original).resize(native, Image.Resampling.LANCZOS)),
                    clean_alpha_haze(np.array(material.convert("RGBA"))),
                    native_face,
                )
                remove = cv2.resize(
                    (far[..., 3] > 3).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST
                )
                extent = max(3, round(3 / xscale) | 1)
                remove = cv2.dilate(remove, np.ones((extent, extent), np.uint8)).astype(bool)
                outer_locks = np.where(remove[..., None], locks, 0)
                locks = np.where(remove[..., None], 0, locks)
        if over_shoulder[..., 3].any() and not rear[..., 3].any():
            # Recover the painted cap at the nape, with each promoted braid removed from its backing.
            rear = macro(1)
            owner = cv2.dilate(
                (over_shoulder[..., 3] > 4).astype(np.uint8), np.ones((13, 13), np.uint8)
            )
            rear[owner != 0] = 0
    curtains = ()
    if rear_curtains:
        from .artprep.rear_curtains import register_rear_curtains

        [rear, *curtains], proof = register_rear_curtains(rear, rear_curtains)
        (out / "rear-curtain-fidelity.json").write_text(json.dumps(proof, indent=2))
    material_evidence = {}
    headwear, accessories = (materials or standard_materials)(
        add,
        macro=macro,
        hair=hair_detail,
        body=body_detail,
        size=size,
        center=center_x,
        neck=neck,
        rear=rear,
        locks=locks,
        crown=crown,
        **(
            {
                "limbs": limb_detail,
                "source": original,
                "face_box": head_box,
                "outer_locks": outer_locks,
                "face_skin": face,
                "neck_art": read(neck_art) if neck_art else None,
                "rear_curtains": curtains,
                "sleeve_drapes": sleeve_drapes,
                "upper_torso_art": upper_torso_art,
                "material_evidence": material_evidence,
            }
            if materials is None
            else {}
        ),
    )
    add_pair(add, "shoulder_lock", over_shoulder, "hair front", "Hair/Front/SwingHair", center_x)
    white, iris, lines = [clean_alpha_haze(read(micro_paths[i]), speck_min_px=3) for i in (1, 2, 3)]
    center = micro_size / 2
    whites = split_bilateral_layer(white, center)
    irises = split_bilateral_layer(iris, center)
    size = (micro_size, micro_size)
    head = np.array(Image.fromarray(read(head_path)).resize(size, Image.Resampling.LANCZOS))
    whites = [
        complete_sclera(white, iris, head) for white, iris in zip(whites, irises, strict=True)
    ]
    boxes = [Image.fromarray(a).getbbox() for a in whites]
    if not all(boxes):
        raise ValueError("双侧眼白未分离，原始拆层已保留，可由 Agent 修订")
    ink = split_facial_lineart(lines, *boxes, center)
    if "mouth_close" not in ink:
        raise ValueError("未定位闭口线，请检查五官拆层")
    front = np.maximum(crown[..., 3], locks[..., 3])
    restore_nose_paint(face, original, boxes, ink["mouth_close"], crop, front)
    source_lip = source_lip_paint(face, original, ink["mouth_close"], crop, front)
    add("face", face, "face", "Head")
    edited = np.array(Image.fromarray(read(expression_path)).resize(size, Image.Resampling.LANCZOS))
    bare = read(micro_paths[0])
    foreground = read(micro_paths[4])[..., 3]
    l, t, extent = crop
    skin = np.array(
        Image.fromarray(face)
        .crop((l, t, l + extent, t + extent))
        .resize(size, Image.Resampling.LANCZOS)
    )
    mask = np.zeros(head.shape[:2], np.uint8)
    for x0, y0, x1, y1 in boxes:
        margin = max(4, round((x1 - x0) * 0.25))
        mask[max(0, y0 - margin) : y1 + margin, max(0, x0 - margin) : x1 + margin] = 1
    lip_box = Image.fromarray(ink["mouth_close"]).getbbox()
    mouth_roi = open_mouth_roi(lip_box, boxes, micro_size)
    ml, mt, mr, mb = mouth_roi
    mask[mt:mb, ml:mr] = 1
    variant = align_and_detint_variant(head, edited, mask)
    measured_eyes = {}
    registered_eyes = []
    for i, (suffix, side) in enumerate([("l", "left"), ("r", "right")]):
        group = "Head/Eye_" + suffix
        lash = ink["eyelash_" + suffix]
        cleaned = clean_iris_remove_lashes(irises[i], lash, whites[i])
        eye = {"white": whites[i], "iris": cleaned}
        for key in ("eyelash", "eyelash_lower", "eyebrow"):
            if key + "_" + suffix in ink:
                eye[key] = ink[key + "_" + suffix]
        eye = register_open_eye(head, skin, foreground, eye, density=micro_size / extent)
        if "eyebrow" in eye:
            eye["eyebrow"] = source_brow(eye["eyebrow"], head, skin, foreground)
        registered_eyes.append(eye)
        add("eyewhite_" + suffix, eye["white"], "eye white " + side, group, True)
        cleaned = eye["iris"]
        pigment, highlight = separate_catchlight(cleaned)
        add("iris_" + suffix, pigment, "eye iris " + side, group, True)
        if highlight is not None:
            add("catchlight_" + suffix, highlight, "eye iris highlight " + side, group, True)
            iris_box = Image.fromarray(cleaned).getbbox()
            before, base, light = (
                Image.fromarray(a).crop(iris_box) for a in (cleaned, pigment, highlight)
            )
            score = compare_paint(before, Image.alpha_composite(base, light), light.getchannel("A"))
            if max(score["max_rgb_error"], score["max_alpha_error"]) > 2:
                raise ValueError(f"虹膜高光重组与拆分前不符：{suffix} {score}")
            measured_eyes["iris_" + suffix] = {
                "combined": score,
                "cuts": {"catchlight_" + suffix: score},
            }
        for key, tags in [
            ("eyelash", "eye lash"),
            ("eyelash_lower", "eye lash lower"),
            ("eyebrow", "brow"),
        ]:
            if key in eye:
                add(key + "_" + suffix, eye[key], tags + " " + side, group, True)
        add(
            "closed_" + suffix,
            extract_closed_lid(variant, bare, foreground, eye["white"]),
            "eye closed " + side,
            group,
            True,
        )

    if expression_art:
        expressions = add_expression_art(
            add, layers, head, skin, foreground, registered_eyes, expression_art
        )
        (out / "expression-art.json").write_text(json.dumps(expressions, indent=2))

    mouth_parts = extract_open_mouth_parts(head, variant, mouth_roi, lip_box)
    surfaces = split_painted_lips(source_lip, original, face) if source_lip is not None else None
    mouth_trim = trim_inner_mouth(mouth_parts, variant) if surfaces is not None else None
    if mouth_trim is None:
        surfaces = None
    for part_id, tags in (
        ("mouth_open", "mouth open"),
        ("tongue", "tongue"),
        ("upper_teeth", "teeth upper"),
    ):
        if part_id in mouth_parts:
            add(part_id, mouth_parts[part_id], tags, "Head/Mouth", True)
    if source_lip is None:
        add("closed_lip", ink["mouth_close"], "mouth closed", "Head/Mouth", True)
    else:
        # The complete closed drawing seals the teeth at rest, including antialiasing.
        # In the open pose the two vermilion surfaces follow opposite sides of the aperture.
        stroke = (
            dense_closed_lip(source_lip, ink["mouth_close"], crop) if surfaces is None else None
        )
        if stroke is not None:
            add("closed_lip", stroke, "mouth closed", "Head/Mouth", True)
        else:
            add("closed_lip", source_lip, "mouth closed", "Head/Mouth")
        if surfaces is not None:
            upper_lip, lower_lip = surfaces
            add("upper_lip", upper_lip, "mouth open upperlip", "Head/Mouth", label="Upper Lip")
            add("lower_lip", lower_lip, "mouth open lowerlip", "Head/Mouth", label="Lower Lip")
    headwear()
    if crown[..., 3].any():
        add("fringe", crown, "hair front", "Hair/Front")
    add_pair(add, "temple_lock", locks, "hair front", "Hair/Front", center_x)
    accessories()
    for side, drop in ear_drops:
        # If the earwear pass independently provided this very same object, prefer its
        # completed hinge. The borrowed copy has already been removed from the face.
        duplicate = False
        for layer in layers:
            if "pendant" not in layer.get("tags", []):
                continue
            p = layer["rect"]
            x, y = int(p["left"]), int(p["top"])
            with Image.open(out / layer["image"]["path"]) as source:
                alpha = np.asarray(source.getchannel("A"))
            target = drop[y : y + alpha.shape[0], x : x + alpha.shape[1], 3] > 80
            if np.count_nonzero(target & (alpha > 80)) > 0.55 * np.count_nonzero(drop[..., 3] > 80):
                duplicate = True
                break
        if not duplicate:
            add(
                "ear_drop_" + side[0],
                drop,
                "ear accessory pendant " + side,
                "Head/Accessories/SwingRibbon",
            )
    artist = load_plan(cut_recipe, layers, {"width": w, "height": h}) if cut_recipe else {}
    # Full-length side curtains have already been repainted separately, including
    # the clean central underpaint. Splitting that backing a second time creates
    # two moving tips at a silhouette that the dedicated curtain already owns.
    split_skip = set(artist) | ({"underhair"} if curtains else set())
    recipes = {**propose_parts(layers, out, skip=split_skip), **artist}
    (out / "part-plan.json").write_text(json.dumps(portable_plan(recipes), indent=2))
    footprints = decoration_footprints(recipes)
    body_groups = {"Body/Clothes", "Body/Arms", "Body/Legs", "Body/Feet"}
    for entry in layers:
        group = entry.get("group", "")
        if group.startswith(("Body/Clothes/", "Body/ShoulderSilk/")):
            body_groups.add(group)
            if group.endswith(("/SwingRibbon", "/PinnedAccessory")):
                with Image.open(out / entry["image"]["path"]) as material:
                    footprints[entry["id"]] = np.asarray(material.getchannel("A")).copy()
    protected_paint = retain_visible_paint(
        layers,
        out,
        original,
        body_plate,
        body_groups,
        decoration_masks=footprints,
        foreground=over_shoulder[..., 3],
    )
    earwear_area = head_underpaint_mask(layers, out, (w, h))
    retain_visible_paint(
        layers,
        out,
        original,
        macro(5),
        {"Hair/Front", "Hair/Rear/Outer", "Head/Ears", "Head/Accessories"},
        underpaint=earwear_area,
    )
    if limb_detail is not None:
        transfer = restore_source_surfaces(layers, out, original)
        transfer.update(material_evidence)
        if mouth_trim is not None:
            transfer["upper_and_lower_lip"] = mouth_trim
        transfer["earwear_hair_underpaint"] = verify_hair_under_earwear(
            layers, out, earwear_area, outer_locks, locks
        )
        transfer["moving_hem_shadows_removed"] = clean_cast_shadows(
            layers, out, limb_detail, (w, h)
        )
        (out / "source-paint.json").write_text(json.dumps(transfer, indent=2))
        # Contour corrections may change a native part's rect by a pixel. Fit normalized
        # author recipes to the final plates before lifting their independent controls.
        artist = load_plan(cut_recipe, layers, {"width": w, "height": h}) if cut_recipe else {}
        recipes = {**propose_parts(layers, out, skip=split_skip), **artist}
        (out / "part-plan.json").write_text(json.dumps(portable_plan(recipes), indent=2))
    apply_registered_cuts(
        layers,
        out,
        original_path,
        recipes,
        measured_parents=measured_eyes,
        protected_paint=protected_paint,
    )
    from .rigging.face_volume import place_ear_accessories_behind_face

    layers[:] = place_ear_accessories_behind_face(layers)
    manifest = LayoutManifest.model_validate(
        {
            "name": name,
            "canvas": {"width": w, "height": h},
            "layers": layers,
        }
    )
    if nose := separate_nose(manifest, out, foreground=front):
        audit = out / "source-paint.json"
        evidence = json.loads(audit.read_bytes()) if audit.is_file() else {}
        evidence["nose_underpaint"] = nose
        audit.write_text(json.dumps(evidence, indent=2))
    return write_layout_manifest(manifest, out / "layout_manifest.json")
