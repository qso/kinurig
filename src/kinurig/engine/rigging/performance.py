"""Author the performance through the public PSD2Live API in its own process."""

from __future__ import annotations

import re

from .face_volume import tuck_far_ears, turn_nose_perspective
from .follow_through import bind_follow_through
from .garment_motion import author_garment_motion
from .idle import ambient_clip, fitted_gesture, grounded_clips, motion_summary
from .lips import mouth_transition
from .material_motion import bind_materials, classify, read_materials, rear_flow
from .part_controls import _base_meshes, bind_parts, describe
from .physics_polish import bind_bust_physics, polish_silk_physics
from .profiles import profile_settings
from .sleeve_clasps import bind_drape_swings, is_shoulder_drape, weight_shoulder_drapes


async def _items(session, scope):
    items = []
    while True:
        page, _ = await session.call("workspace_inspect", {"scope": scope, "offset": len(items)})
        items.extend(page["items"])
        if not page["items"] or len(items) >= page["total"]:
            return items


async def _tune(session, motion_profile, face_scale, mouth, *, standing_legs=False):
    p = profile_settings(motion_profile)
    if not 0 <= face_scale <= 1:
        raise ValueError("face_scale must be between zero and one")
    gain = {"calm": 0, "lively": 0.55, "dancer": 1}[motion_profile]
    # Horizontal projection is most sensitive to the span of the source face and
    # to the fitted depth. Preserve yaw and vertical travel during a pitch repair.
    values = {
        "face/fitted": {
            "style": p.style,
            "turn": p.turn * (0.72 + 0.28 * face_scale),
            "look": p.look * (0.72 + 0.28 * face_scale),
            "depth": 60 + (p.depth - 60) * face_scale,
            "perspective": p.perspective * face_scale,
            "gazeHold": 26,
            "cheekSwing": 11 * gain,
            "hairFollow": 14 + 14 * gain,
            "hairLead": 26 * gain,
            "backParallax": 30 * gain,
            "accessory": 6,
        },
        "eye/fitted": {"lowerShare": 15, "lashSquash": 88},
        "eye.gaze-lid": {"follow": 32 + 10 * gain},
        "eye.highlight": {"parallax": 100 + 26 * gain},
        "eye.aftershock": {"softness": 100 + 16 * gain},
        # Subtle, natural dual-axis bust bounce (paired with BustWaterX/Y damped physics)
        # so the chest moves gently with body motion and settles cleanly at rest.
        "body.bust": {"bounce": 72 + 18 * gain},
        "hair/chains": {"swing": 85 + 42 * gain, "softness": 50 + 15 * gain},
        "outfit.ribbons": {"swing": 95 + 40 * gain},
    }
    tuning = {
        "eye/fitted": {
            "gazeX": 11.5,
            "gazeY": 9.0,
            "irisJellyStretch": 8 + 6 * gain,
            "irisJellySquash": 3 + 2 * gain,
            "eyeFarShrink": 2.0,
            "eyeNearGrow": 0.0,
            "eyeTiltStretch": 1.0,
        },
        # Adapt torso axial twist to stance geometry:
        # - Standing full-body figures have feet planted on the ground, so upper-body
        #   turn must ease smoothly down into the pelvis (`turnFade=0.60`) with paired
        #   gentle hip follow (`hipShift=0.9..1.25%`) so torso and thighs never separate.
        # - Seated / half-body figures can safely rotate further at the upper torso.
        "body/legacy": {
            "turnDegrees": (11.0 + 6.5 * gain) if standing_legs else (12.0 + 6.5 * gain),
            "turnFade": 0.60 if standing_legs else 0.55,
            "armSwingDegrees": 4.5 + 3.0 * gain,
            "hipShift": (0.9 + 0.35 * gain) if standing_legs else (0.8 + 0.5 * gain),
            "sink": 1.0 + 0.6 * gain,
            "rise": 0.6 + 0.4 * gain,
            "kneesIn": 0.0,
            "kneesInRest": 0.0,
            "leanDegrees": 13.0 + 6.0 * gain,
            "leanBackDegrees": 6.5 + 3.5 * gain,
            "pelvisShare": 34.0,
            "bodyZDegrees": 2.4 + 1.4 * gain,
            "breathLift": 2.2 + 1.3 * gain,
            "torsoDepth": 86.0 if standing_legs else 94.0,
            "turnCameraDistance": (2.75 - 0.15 * gain) if standing_legs else (2.55 - 0.20 * gain),
        },
    }
    stack, _ = await session.call("modifier", {}, op="stack")
    for e in stack["entries"]:
        typ, config = e["type"], e["config"]
        if typ in {"eye.see-through", "brow.see-through", "eye.aftershock"}:
            # See-through copies can float behind independently moving strands.
            # Native blink aftershock and gaze-lid v2 cannot share the same eyelid.
            # Use gaze-lid, retain iris jelly, and key the opening rebound in Idle.
            await session.write("modifier", {"id": e["id"], "enabled": False}, op="enable")
            continue
        if typ == "mouth/fitted" and "closed_visibility" in mouth:
            config["closedMouthVisibility"] = mouth["closed_visibility"]
        elif typ not in values and typ not in tuning:
            continue
        if typ in values:
            config.setdefault("values", {}).update(values[typ])
        if typ in tuning:
            config.setdefault("tuning", {}).update(tuning[typ])
        if typ == "body/legacy":
            config["strength"] = 1.0
        await session.write("modifier", {"id": e["id"], "type": typ, "config": config}, op="update")


async def _skeleton(
    session, layers, motion_profile, asset_dir=None, canvas=None, *, anatomy=None, guides=None
):
    limbs = {
        tag: {
            side
            for x in layers
            if tag in x.get("tags", [])
            for side in ("left", "right")
            if side in x["tags"]
        }
        for tag in ("arm", "leg")
    }
    if not any(sides == {"left", "right"} for sides in limbs.values()):
        return {"enabled": False, "bones": [], "reason": "No independently layered limb pair"}
    await session.write("skeleton", {}, op="auto")
    result, _ = await session.call("skeleton", {}, op="get")
    spec = result["spec"]
    if motion_profile == "dancer":
        spec["sampling"].update(tolerancePx=0.75, minimumStepDegrees=5, maxMeshKeyforms=900)
    registered_arms = {}
    meshes = await _base_meshes(session)
    if asset_dir is not None:
        from .arm_anchors import register_arm_bones

        registered_arms = register_arm_bones(spec, layers, meshes, asset_dir)
    if anatomy:
        from .arm_anchors import register_cut_limbs

        registered_arms.update(register_cut_limbs(spec, meshes, anatomy, guides or {}))
    clasp_mounts = weight_shoulder_drapes(spec, layers, meshes, canvas)
    for bone in spec["bones"]:
        if bone["role"] == "TAIL":
            bone["flex"] = True
    await session.write("skeleton", {"spec": spec}, op="put")
    project, _ = await session.call("workspace_inspect", {"scope": "project"})
    return {
        "enabled": bool(spec.get("enabled")),
        "registered_arm_anchors": registered_arms,
        "shoulder_clasps": clasp_mounts,
        "sampling": spec["sampling"],
        "bones": [
            {
                k: b[k]
                for k in (
                    "id",
                    "role",
                    "side",
                    "head",
                    "tail",
                    "drawables",
                    "minAngle",
                    "maxAngle",
                    "ik",
                    "flex",
                )
                if k in b
            }
            for b in spec["bones"]
        ],
        "quality": project["quality"].get("skeleton", {}),
    }


def _cloth_layers(layers, canvas, info, decisions=None):
    decisions = decisions or {}
    # Older layouts predate the skirt tag. A split rear panel behind two
    # independent legs is a positive depth cue. A generic bottom may be shorts.
    standing = {"left", "right"} <= {
        side
        for row in layers
        if "leg" in row.get("tags", [])
        for side in ("left", "right")
        if side in row["tags"]
    }
    # Never simulate a skin detail or the entire torso. A fitted short haircut may
    # only offer a long temple lock; for a bald character no hair solver is needed.
    candidates = {"hair": [], "ribbon": [], "skirt": []}
    for layer in layers:
        desc = describe(layer)
        tags = set(layer.get("tags", []))
        variant = layer.get("variant") or {}
        rest = (
            not variant
            or variant.get("type") == "none"
            or (variant.get("type") == "switch" and variant.get("switch_id") == 0)
        )
        if decisions.get(layer.get("id")) in {"rigid", "fitted", "flower", "skin", "paint"}:
            continue
        if not rest or layer["id"] not in info:
            continue
        x1, y1, x2, y2 = info[layer["id"]]["bounds"]
        height, width = y2 - y1, x2 - x1
        if height < canvas["height"] * 0.072 or width <= 0:
            continue
        if desc and "hair" in tags and desc[2] in {"lock", "rear", "long", "fringe"}:
            if height >= width * 1.4:
                candidates["hair"].append((height, layer))
        elif (
            "bottom" in tags
            and not tags.intersection({"rigid", "ribbon", "leg"})
            and (
                "skirt" in tags
                or "skirt" in layer["name"].lower()
                or (
                    standing
                    and (layer.get("group") or "").endswith("/Clothes/Rear")
                    and height > canvas["height"] * 0.14
                )
            )
        ):
            candidates["skirt"].append((height, layer))
        elif desc and desc[2] == "ribbon" and not tags.intersection({"ear", "rigid"}):
            candidates["ribbon"].append((height, layer))
    selected = {}
    for kind, items in candidates.items():
        if not items:
            continue
        ranked = [layer for _, layer in sorted(items, key=lambda x: -x[0])]
        # With several long strands on one side, leave at least one live solver
        # on the other side. Additional strands retain their own manual controls.
        bilateral = []
        for side in ("left", "right"):
            first = next((layer for layer in ranked if side in layer["tags"]), None)
            if first and first not in bilateral:
                bilateral.append(first)
        remaining = [layer for layer in ranked if layer not in bilateral]
        # Two side flaps must not exclude the central train from the solver.
        # Reserve one slot for an unsided back panel on three-piece skirts.
        order = bilateral + remaining
        if kind == "skirt":
            center = next(
                (l for l in remaining if not {"left", "right"}.intersection(l["tags"])), None
            )
            order = (
                bilateral + ([center] if center else []) + [l for l in remaining if l is not center]
            )
        selected[kind] = order[: (3 if kind == "skirt" else 4)]
    # A weighted ornament should never force a neighbouring silk streamer
    # to inherit a stiffer solver (or lose its own damping in a mixed outfit).
    ribbons = selected.get("ribbon", [])
    pendants = [
        l
        for l in ribbons
        if (decisions.get(l["id"]) or classify(l, {"profile": "ribbon"})) == "chain"
    ]
    if 0 < len(pendants) < len(ribbons):
        selected["ribbon"] = [l for l in ribbons if l not in pendants]
        selected["pendant"] = pendants
    return selected


async def _capsule(session, layers, meshes, info, canvas):
    shirts = [
        l
        for l in layers
        if "top" in l.get("tags", [])
        and not l.get("variant")
        and not describe(l)
        and l["id"] in meshes
    ]
    if not shirts:
        return []

    def area(layer):
        left, top, right, bottom = info[layer["id"]]["bounds"]
        return (right - left) * (bottom - top)

    body = max(shirts, key=area)
    mesh = meshes[body["id"]]["target"]
    data, _ = await session.call(
        "workspace_call",
        {"target": mesh, "section": "vertices", "limit": 4096},
        operation="mesh_get_topology",
    )
    vertices = data["items"]
    if len(vertices) < 3:
        return []
    left, top, right, bottom = data["bounds"]
    middle = (left + right) / 2

    def nearest(fraction):
        y = top + (bottom - top) * fraction
        return min(vertices, key=lambda p: (p[1] - middle) ** 2 + (p[2] - y) ** 2)[0]

    a, b = nearest(0.30), nearest(0.74)
    if a == b:
        return []
    l, _, r, _ = info[body["id"]]["bounds"]
    radius = max(1, min((r - l) * 0.075, canvas["width"] * 0.025))
    return [
        {
            "mesh": mesh.removeprefix("mesh:"),
            "a": a,
            "b": b,
            "radius": radius,
            "radius_b": radius * 0.80,
            "friction": 0.12,
        }
    ]


async def _root_pin(session, target):
    topology, _ = await session.call(
        "workspace_call",
        {"target": target, "section": "vertices", "limit": 4096},
        operation="mesh_get_topology",
    )
    vertices = list(topology["items"])
    while len(vertices) < topology["vertex_count"]:
        page, _ = await session.call(
            "workspace_call",
            {"target": target, "section": "vertices", "offset": len(vertices), "limit": 4096},
            operation="mesh_get_topology",
        )
        if not page["items"]:
            raise ValueError(f"无法取得完整的布料网格 {target}")
        vertices.extend(page["items"])
    top, bottom = topology["bounds"][1::2]
    length = bottom - top
    if length <= 0 or not vertices:
        raise ValueError(f"不能在空布料网格 {target} 上生成根部固定点")
    weight = [max(0, min(1, (0.42 - (y - top) / length) / 0.26)) for _, _, y in vertices]
    return {
        "op": "vertex_group_put",
        "target": target,
        "name": "preset_pin",
        "kind": "pin",
        "weights": weight,
    }


async def _simulations(session, candidates, meshes, obstacles, gain, training):
    result = []
    for part, layers in candidates.items():
        kind = "hair" if part == "hair" else "cloth"
        targets = [
            {"kind": "mesh", "id": meshes[l["id"]]["target"].removeprefix("mesh:")} for l in layers
        ]
        preset = (
            "clothing"
            if kind == "cloth"
            else "back_hair"
            if all("back" in l["tags"] for l in layers)
            else "front_hair"
        )
        try:
            plan, _ = await session.call(
                "modifier", {"type": "simulation", "preset": preset, "targets": targets}, op="plan"
            )
            planned = [
                weight
                for entry in plan["entries"]
                for weight in entry["config"].get("automatic_weights", [])
            ]
        except RuntimeError as error:
            missing_preset = {
                "clothing": "No clothing meshes",
                "front_hair": "No front hair meshes",
                "back_hair": "No back hair meshes",
            }[preset]
            if missing_preset not in str(error):
                raise
            planned = []
        # The native clothing classifier can return fully fixed weights on a skirt or
        # omit an attached ribbon. Replace only those unusable pins on the actual mesh.
        by_mesh = {
            p["target"]: p
            for p in planned
            if p.get("kind") == "pin"
            and min(p["weights"], default=1) < 0.2
            and max(p["weights"], default=0) > 0.8
        }
        pins = []
        for layer, t in zip(layers, targets, strict=True):
            target = "mesh:" + t["id"]
            # A separately drawn shoulder veil is classified as a top garment by
            # the compiler. Its attachment is the upper-arm clasp, not the neckline
            # pins a bodice receives. This holds for default and switchable sleeves.
            shoulder = is_shoulder_drape(layer)
            pin = None if shoulder else by_mesh.get(target)
            if pin is None:
                pin = await _root_pin(session, target)
            pins.append(pin)
        sim_id, label, material = {
            "hair": ("Locks", "Hair tips", "fine_hair"),
            "ribbon": ("Silk", "Free ribbons", "silk"),
            "pendant": ("WeightedSilk", "Weighted ornaments", "silk"),
            "skirt": ("Hem", "Structured skirt", "cotton"),
        }[part]
        await session.write(
            "simulation",
            {
                "id": sim_id,
                "name": label,
                "kind": kind,
                "targets": sorted(t["id"] for t in targets),
                "material_preset": material,
                "groups": {"pin": "preset_pin"},
                "auto_bake": False,
            },
            op="put",
        )
        stack, _ = await session.call("modifier", {}, op="stack")
        source = next(
            e for e in stack["entries"] if e["type"] == "simulation" and e["config"]["id"] == sim_id
        )
        config = source["config"]
        config["auto_bake"] = True
        # Higher damping and controlled exaggeration keep skirt/ribbon/hair motion
        # silky and grounded without high-frequency jelly flutter.
        if part == "skirt":
            config["material"].update(goal=0.74, bend=0.74, area=0.90, damping=12.0, slack=0.008)
        elif part in {"ribbon", "pendant"}:
            config["material"].update(goal=0.52, bend=0.46, area=0.74, damping=10.5, slack=0.014)
        elif part == "hair":
            config["material"].update(goal=0.52, damping=11.0)
        config.update(
            automatic_weights=pins,
            vertical=True,
            modes=3,
            keys=7,
            blend_shapes=True,
            exaggeration=1.0 + 0.06 * gain,
            obstacles=obstacles,
            training_clips=training,
        )
        await session.write(
            "modifier", {"id": source["id"], "type": "simulation", "config": config}, op="update"
        )
        # A newly unbaked source is disabled until its pins and material are present.
        # Enabling after configuration runs the bake on that exact geometry.
        await session.write("modifier", {"id": source["id"], "enabled": True}, op="enable")
        stack, _ = await session.call("modifier", {}, op="stack")
        sim = next(
            e for e in stack["entries"] if e["type"] == "simulation" and e["config"]["id"] == sim_id
        )
        axes = [
            o["id"]
            for o in sim["contributions"]
            if o["kind"] == "parameter" and o["change"] == "added"
        ]
        if not sim["effective_enabled"] or not axes:
            raise ValueError(
                f"XPBD {sim_id} 缺少烘焙输出 {sim['status']}: {sim.get('error') or sim['missing_dependencies']}"
            )
        result.append(
            {
                "id": sim_id,
                "preset": preset,
                "material": material,
                "material_parameters": config["material"],
                "kind": kind,
                "layers": [l["id"] for l in layers],
                "meshes": [t["id"] for t in targets],
                "pins": [
                    {
                        "mesh": p["target"],
                        "root_vertices": sum(v >= 0.8 for v in p["weights"]),
                        "free_vertices": sum(v < 0.2 for v in p["weights"]),
                    }
                    for p in pins
                ],
                "obstacles": obstacles,
                "training_clips": list(training),
                "baked_parameters": axes,
            }
        )
    return result


async def _hair_shadow(session, layers, meshes, parts):
    # Flat source artwork already has its own skin and neck shading.
    # Retain only the soft cast attached to the real bangs and clipped to face skin.
    face = {
        meshes[l["id"]]["target"].removeprefix("mesh:") for l in layers if l.get("tags") == ["face"]
    }
    bangs = {
        meshes[l["id"]]["target"].removeprefix("mesh:")
        for l in layers
        if {"hair", "front"} <= set(l.get("tags", [])) and not l.get("variant")
    }
    if not face or not bangs:
        return []
    await session.write(
        "workspace_call", {"include_covered": False}, operation="shadow_auto_generate"
    )
    stack, _ = await session.call("modifier", {}, op="stack")
    accepted = []
    parts_by_mesh = {part["mesh"]: part for part in parts}
    for entry in stack["entries"]:
        if entry["type"] not in {"shadow.cast", "shadow.form"}:
            continue
        cfg = entry["config"]
        if (
            entry["type"] == "shadow.cast"
            and face.intersection(cfg.get("receivers", []))
            and bangs.intersection(cfg.get("casters", []))
        ):
            face_width = next(row["rect"]["width"] for row in layers if row.get("tags") == ["face"])
            cfg.update(
                distance=min(200, face_width * 0.044),
                softnessOverride=min(48, max(1, face_width * 0.012)),
                rootPinning=0.7,
                parallax=1.25,
            )
            await session.write(
                "modifier", {"id": entry["id"], "type": entry["type"], "config": cfg}, op="update"
            )
            accepted.append(entry["id"])
            casters = set(cfg["casters"])
            for drawable in entry["contributions"]:
                if drawable["kind"] != "mesh" or drawable["change"] != "added":
                    continue
                try:
                    origin = bytes.fromhex(drawable["id"].rsplit(":", 1)[-1]).decode()
                except (UnicodeDecodeError, ValueError):
                    continue
                caster = origin.removeprefix("cast:")
                if origin.startswith("cast:") and caster in casters and caster in parts_by_mesh:
                    parts_by_mesh[caster].setdefault("dependent_meshes", []).append(drawable["id"])
        else:
            await session.write("modifier", {"id": entry["id"], "enabled": False}, op="enable")
    await session.write("workspace_call", {"intensity": 0.34}, operation="shadow_world_set")
    return accepted


async def _source_preset(session, kind, preset, targets):
    plan, _ = await session.call(
        "modifier",
        {
            "type": kind,
            "preset": preset,
            "targets": targets,
        },
        op="plan",
    )
    config = plan["entries"][-1]["config"]
    await session.write("modifier", {"type": kind, "targets": targets, "config": config}, op="add")
    stack, _ = await session.call("modifier", {}, op="stack")
    entry = stack["entries"][-1]
    if not entry["effective_enabled"]:
        raise ValueError(f"{preset}: {entry['status']} {entry['missing_dependencies']}")
    return next((r["id"] for r in entry["contributions"] if r["kind"] == kind), None)


async def _expressions(session, layers, params):
    texture_ids = sorted(
        {v["parameter"] for l in layers if (v := l.get("variant")) and v["type"] == "toggle"}
    )
    names = {
        "ParamExprBlush": "Blush",
        "ParamExprStarEyes": "Star Eyes",
        "ParamExprHeartEyes": "Heart Eyes",
        "ParamExprTears": "Tears",
    }
    result = []
    for p in texture_ids:
        if p not in params:
            raise ValueError(f"贴图表情缺少独立参数 {p}")
        name = names.get(p, p.removeprefix("Param"))
        key = re.sub(r"[^A-Za-z0-9_-]", "_", p)[:56]
        await session.write(
            "expression",
            {
                "expression": {
                    "id": key,
                    "name": name,
                    "fade_in": 0.18,
                    "fade_out": 0.25,
                    "entries": [{"parameter": p, "blend": "OVERWRITE", "value": 1}],
                }
            },
            op="put",
        )
        result.append({"id": key, "name": name, "parameter": p})
    return result


async def _scale_motion_curves(session, clip_id, gains):
    data, _ = await session.call("motion", {"id": clip_id}, op="get")
    clip = data["clip"]
    for curve in clip["curves"]:
        gain = gains.get(curve["parameter"])
        if gain is None:
            continue
        for key in curve["keys"]:
            key["value"] *= gain
            for handle in ("in", "out"):
                if key.get(handle):
                    key[handle][1] *= gain
    clip.pop("builtin", None)
    await session.write("motion", {"clip": clip}, op="put")


async def _hinge_earrings(session, layers, meshes):
    # The scaffold puts ear and pendant under the same occlusion warp. The face
    # compiler also applies a second, *direct* depth projection only to the
    # pendant surface. Let the shared warp carry the root; keep both swing warps.
    ears = {}
    for layer in layers:
        tags = set(layer.get("tags", []))
        side = next((side for side in ("left", "right") if side in tags), None)
        if "ear" in tags and "accessory" not in tags and side and layer["id"] in meshes:
            ear, _ = await session.call(
                "workspace_inspect", {"target": meshes[layer["id"]]["target"]}
            )
            if ear.get("inherited"):
                ears[side] = ear["inherited"][0]["target"]
    edits = []
    for layer in layers:
        tags = set(layer.get("tags", []))
        side = next((side for side in ears if side in tags), None)
        if not (side and {"ear", "accessory"} <= tags and layer["id"] in meshes):
            continue
        target = meshes[layer["id"]]["target"]
        obj, _ = await session.call("workspace_inspect", {"target": target})
        ancestors = {row["target"] for row in obj.get("inherited", [])}
        axes = set(obj.get("axes", {}))
        if ears[side] in ancestors and axes and axes <= {"ParamAngleX", "ParamAngleY"}:
            edits.append({"op": "reset", "to": "default", "all_keys": True, "target": target})
    if edits:
        await session.write("workspace_call", {"changes": edits}, operation="keyform_apply")
    return [edit["target"] for edit in edits]


async def author_performance(
    session,
    layout,
    items,
    motion_profile,
    face_scale,
    asset_dir,
    *,
    strips=None,
    anatomy=None,
    measured=None,
    skin_checkpoint=None,
    planning=None,
):
    layers, canvas = layout["layers"], layout["canvas"]
    info = {i["id"]: i for i in items}
    mouth = mouth_transition(layers, asset_dir)
    standing_legs = {"left", "right"} <= {
        side
        for row in layers
        if "leg" in row.get("tags", []) and not row.get("reference")
        for side in ("left", "right")
        if side in row.get("tags", [])
    }
    await _tune(session, motion_profile, face_scale, mouth, standing_legs=standing_legs)
    from . import bodice

    anatomy = anatomy or {}
    measured = measured or {}
    await bodice.setup(session, anatomy.get("bust"))
    decisions = read_materials(layers, asset_dir)
    flow = rear_flow(layers, asset_dir) if motion_profile != "calm" else {}
    from .cuff import bind_cuffs
    from .part_controls import control_map

    mounts = {}
    prepared = None
    strips = strips or {}
    if anatomy.get("arms"):
        # Skinning may insert joint rings and reindex the imported triangles.
        # Fit the local dial in the pre-skin space, exactly once.
        base = await _base_meshes(session)
        local = control_map(layers, decisions, flow)
        await bind_cuffs(session, layers, local, base, sides=set(anatomy["arms"]))
        mounts = {p["layer"]: p["clasp"] for p in local if p.get("clasp")}
        from .draped_physics import author_draped_physics
        from .material_motion import material_plan, tune_generated

        if motion_profile == "dancer":
            await author_draped_physics(session, [], strips=strips)
        prepared = await tune_generated(
            session,
            layers,
            base,
            material_plan(layers, local, base, asset_dir),
            flow,
            motion_profile,
            {p["id"]: p for p in await _items(session, "parameters")},
            (await session.call("modifier", {}, op="stack"))[0]["entries"],
        )
    skeleton = await _skeleton(
        session, layers, motion_profile, asset_dir, canvas, anatomy=anatomy, guides=measured
    )
    for key, mount in mounts.items():
        skeleton["shoulder_clasps"][key].update(mount)
    if anatomy.get("arms"):
        from .arm_fit import fit_gesture_range

        await fit_gesture_range(session, skeleton, mounts, skin_checkpoint)
    candidates = _cloth_layers(layers, canvas, info, decisions)
    # A cloth bake can erase direct keyforms. Dedicate a single solver to
    # a continuous streamer while leaving pendants and broad panels alone.
    if strips:
        for section in list(candidates):
            candidates[section] = [r for r in candidates[section] if r["id"] not in strips]
            if not candidates[section]:
                del candidates[section]
    if flow:
        # Keep the same physical parent response across all rear plates. Only
        # the small terminal locks get additional lateral and vertical lag.
        candidates["hair"] = [
            layer for layer in layers if flow.get(layer["id"], {}).get("role") == "mantle"
        ]
        if not candidates["hair"]:
            candidates.pop("hair")
    simulated = {l["id"] for group in candidates.values() for l in group} | strips.keys()
    # Author physical keyforms in the mesh's canvas frame. Adding the
    # artist's local warp first changes the unit of a displacement (especially
    # on small brooches). This order also preserves the manual trim controls.
    if bust := anatomy.get("bust"):
        simulated.update((bust["layer"], *bust["attachments"]))
        bust_physics = await bodice.bind(
            session,
            bust,
            await _base_meshes(session),
            measured,
            {p["id"]: p for p in await _items(session, "parameters")},
            decisions,
            motion_profile,
        )
    # Sample and key the carrier before adding the local adjustment warps.
    # An idle or speech warp on a section skews its measured width.
    streamers = {}
    if strips:
        from .streamer import bind_strips

        base = await _base_meshes(session)
        surfaces = [{"layer": k, "mesh": base[k]["target"][5:]} for k in strips]
        streamers = await bind_strips(
            session, strips, surfaces, {p["id"]: p for p in await _items(session, "parameters")}
        )
    parts = await bind_parts(
        session,
        layers,
        motion_profile=motion_profile,
        simulated=simulated,
        materials=decisions,
        flow=flow,
        strips=strips,
        anchored=mounts,
    )
    for part in parts:
        if part["layer"] in mounts:
            part["clasp"] = mounts[part["layer"]]
    labels = {}
    if asset_dir and (asset_dir / "motion-surfaces.json").is_file():
        import json

        labels = json.loads((asset_dir / "motion-surfaces.json").read_bytes()).get("labels", {})
        for part in parts:
            if label := labels.get(part["layer"]):
                part["label"] = label
    meshes = await _base_meshes(session)
    earmounts = await _hinge_earrings(session, layers, meshes)
    ear_turns = await tuck_far_ears(session, layers, meshes)
    nose_turn = await turn_nose_perspective(session, layers, meshes)
    params = {p["id"]: p for p in await _items(session, "parameters")}
    textures = await _expressions(session, layers, params)
    roles = {b["role"] for b in skeleton["bones"]}
    library = ["Sway", "Shy", "HeadTilt"]
    if "UPPER_ARM" in roles:
        library += ["Wave"]
    irises = [
        meshes[l["id"]]["target"]
        for l in layers
        if {"iris", "eye"} <= set(l.get("tags", []))
        and "highlight" not in l["tags"]
        and not l.get("variant")
    ]
    if irises and "ParamEyeBallForm" in params:
        await _source_preset(
            session,
            "physics",
            "PhysicsEyeJelly",
            [{"kind": "mesh", "id": m.removeprefix("mesh:")} for m in irises],
        )
    torso = next(
        (
            meshes[l["id"]]["target"]
            for l in layers
            if "top" in l.get("tags", []) and not describe(l)
        ),
        next(iter(meshes.values()))["target"],
    )
    await _source_preset(
        session, "motion", "Sway", [{"kind": "mesh", "id": torso.removeprefix("mesh:")}]
    )
    seeded = []
    fitted = []
    for builtin in library[1:]:
        clip_id = "show_" + builtin.lower()
        try:
            await session.write("motion", {"builtin": builtin, "id": clip_id}, op="seed_builtin")
            seeded.append(clip_id)
        except RuntimeError as exc:
            if "must lie within the clip and parameter ranges" not in str(exc):
                raise
            await session.write("motion", {"clip": fitted_gesture(builtin, params)}, op="put")
            fitted.append(builtin)
    if "UPPER_ARM" in roles:
        arm_gain = {
            f"ParamArm{side}{joint}": gain
            for side in "LR"
            for joint, gain in (("A", 0.32), ("B", 0.20))
        }
        for clip in seeded:
            await _scale_motion_curves(session, clip, arm_gain)
    if "THIGH" in roles:
        for clip in grounded_clips(params):
            await session.write("motion", {"clip": clip}, op="put")
            library.append(clip["name"])
    for interactive in (False, True):
        clip = ambient_clip(
            interactive=interactive, motion_profile=motion_profile, parameters=params
        )
        await session.write("motion", {"clip": clip}, op="put")
    await session.write("hit_area", {}, op="preset")
    hit, _ = await session.call("hit_area", {}, op="list")
    shadows = await _hair_shadow(session, layers, meshes, parts)
    obstacles = await _capsule(session, layers, meshes, info, canvas) if candidates else []
    sims = await _simulations(
        session, candidates, meshes, obstacles, profile_settings(motion_profile).swing_gain, {}
    )
    if any(is_shoulder_drape(layer) for layer in layers):
        await bind_drape_swings(session, layers, parts, await _base_meshes(session))
    panel_meshes = {p["layer"]: p["mesh"] for p in parts if p["profile"] == "fitted"}
    panels = [
        (panel_meshes[layer["id"]], side)
        for layer in layers
        if layer["id"] in panel_meshes
        for side in ("left", "right")
        if side in layer["tags"]
    ]
    if not bust:
        bust_physics = await bind_bust_physics(
            session, params, panels=panels, profile=motion_profile
        )
    silk_physics = await polish_silk_physics(session)
    garment_motion = await author_garment_motion(
        session, sims, params, motion_profile, layer_info=info
    )
    material_motion = await bind_materials(
        session,
        layers,
        parts,
        motion_profile,
        params,
        skeleton,
        asset_dir=asset_dir,
        prepared=prepared,
    )
    for surface in material_motion.get("surfaces", {}).values():
        if surface["layer"] in labels:
            surface["name"] = labels[surface["layer"]]
    if measured:
        material_motion["anatomy"] = measured
    if streamers:
        material_motion["streamers"] = streamers
    if motion_profile == "dancer":
        material_motion["follow_through"] = await bind_follow_through(
            session, layers, parts, params, skeleton, material_motion, asset_dir, planning=planning
        )
    for sim in sims:
        if sim["id"] in material_motion.get("solver_materials", {}):
            sim["material_parameters"] = material_motion["solver_materials"][sim["id"]]
    for channel in garment_motion:
        if channel["parameter"].startswith("ParamHem") and motion_profile != "calm":
            channel["segments"] = 4
    return (
        parts,
        {
            "motion_profile": motion_profile,
            "face_scale": face_scale,
            "skeleton": skeleton,
            "simulations": sims,
            "bust_physics": bust_physics,
            "silk_physics": silk_physics,
            "garment_motion": garment_motion,
            "material_motion": material_motion,
            "hit_areas": hit["hit_areas"],
            "expressions": textures,
            "motions": library,
            "range_fitted_gestures": fitted,
            "limb_choreography": "grounded",
            "preset": "modern-full",
            "hair_shadows": shadows,
            "earring_anchors": earmounts,
            "far_ear_mounts": ear_turns,
            "nose_turn": nose_turn,
            "eyelids": "gaze-lid with keyed blink rebound",
            "mouth_transition": mouth,
            "simulation_training": "rig poses",
            "parameter_ranges": {
                p: [q["min"], q["max"]]
                for p, q in params.items()
                if p.startswith(
                    ("ParamAngle", "ParamBody", "ParamEye", "ParamArm", "ParamSkel", "ParamMouth")
                )
            },
        },
        motion_summary(motion_profile=motion_profile, parameters=params),
    )
