"""Independent Cubism controls for registered hair, trim and pinned ornaments."""

import hashlib
import re

from .profiles import profile_settings
from .sleeve_clasps import hanging_frames, is_shoulder_drape

_LABELS = {
    "fringe": "刘海主体",
    "bang": "刘海发束",
    "rear_strand": "后发发束",
    "temple_lock": "鬓发",
    "underhair": "后发主体",
    "outer_hair": "后侧长发",
    "back_wave": "后侧发帘",
    "accent_lock": "外侧渐染发束",
    "nape": "后颈发束",
    "ribbon1": "长飘带",
    "ribbon2": "短飘带",
    "ribbon": "飘带",
    "sleeve_silk": "披帛",
    "ornament": "发饰",
    "earring": "耳坠",
    "ear_drop": "耳坠",
    "costume_jewel": "衣饰",
    "tassel": "流苏",
    "name_badge": "胸牌",
    "chest_knot": "胸前绳结",
    "chest_tassel": "胸前流苏",
    "chest_cord": "胸前横绳",
    "waist_streamer": "腰间花带",
    "waist_tassel": "腰间流苏",
    "bodice_panel": "胸衣裁片",
    "bodice_trim": "领缘",
    "bodice_brooch": "胸前饰件",
    "collar_drop": "颈饰",
    "sleeve_flounce": "荷叶袖口",
    "sleeve_bow": "袖结",
    "skirt_petal": "前裙翻片",
    "train_panel": "后裙侧片",
    "belt_clasp": "腰扣",
    "catchlight": "眼睛高光",
}

# Segment count, automatic tip excursion as a fraction of length, pinned fraction,
# manual bending angle. A short fringe and a long ribbon need different leverage.
_SWINGS = {
    "scalp": (2, 0.035, 0.70, 2.5),
    "fringe": (2, 0.12, 0.42, 7),
    "lock": (2, 0.20, 0.38, 9),
    "rear": (3, 0.21, 0.36, 9),
    "long": (3, 0.29, 0.32, 11),
    "ribbon": (3, 0.34, 0.18, 13),
    "flounce": (2, 0.085, 0.48, 6),
    "petal": (2, 0.105, 0.46, 7),
    "fitted": (1, 0, 0, 0),
    "pinned": (1, 0, 0, 5.5),
    "sewn": (1, 0, 0, 0),
    "cord": (1, 0, 0, 0),
    "glint": (1, 0, 0, 0),
}
_GROUPS = {
    "SwingHair": "long",
    "SwingLock": "lock",
    "SwingFringe": "fringe",
    "SwingRear": "rear",
    "SwingRibbon": "ribbon",
    "SwingSleeve": "flounce",
    "SwingPetal": "petal",
    "FittedPanel": "fitted",
    "PinnedAccessory": "pinned",
    "SewnDetail": "sewn",
    "DrapedCord": "cord",
}


def describe(layer):
    tags = set(layer.get("tags", []))
    name = layer["name"]
    stem = re.sub(r"_[lr]$", "", name)
    profile = _GROUPS.get((layer.get("group") or "").rsplit("/", 1)[-1])
    if "hair" in tags:
        group = "后发" if "back" in tags else "前发"
        if not profile:
            profile = {
                "underhair": "scalp",
                "fringe": "scalp",
                "outer_hair": "long",
                "temple_lock": "lock",
            }.get(stem, "rear" if group == "后发" else "fringe")
    elif {"eye", "iris", "highlight"} <= tags:
        group, profile = "眼睛", "glint"
    elif {"ear", "accessory"} <= tags or {"neck", "accessory"} <= tags:
        group, profile = "衣饰", profile or "ribbon"
    elif "headwear" in tags:
        group = "头饰"
        profile = profile or ("ribbon" if stem in ("ribbon1", "ribbon2") else "pinned")
    elif profile:
        group = "衣饰"
    else:
        return None
    family, _, number = stem.rpartition("_")
    if not family or not number.isdecimal():
        family, number = stem, ""
    label = _LABELS.get(family, name)
    if number and family in _LABELS:
        label += " " + number
    if stem.startswith("shirt_button_"):
        label = "衬衫纽扣 " + stem.rsplit("_", 1)[1]
    if family in _LABELS and tags & {"left", "right"}:
        label += " · " + ("角色左" if "left" in tags else "角色右")
    return group, label, profile


async def _base_meshes(session):
    result = {}
    offset = 0
    while True:
        page, _ = await session.call("workspace_inspect", {"scope": "objects", "offset": offset})
        for obj in page["items"]:
            if obj["target"].startswith("mesh:") and not obj["target"].startswith("mesh:modifier:"):
                result[obj["layerId"]] = obj
        offset += len(page["items"])
        if not page["items"] or offset >= page["total"]:
            return result


def _operation(profile, sign, strip=None):
    if strip and strip.get("section") in (0, 1):
        # Small manual correction confined to the middle of the piece.
        # Both seams follow the continuous material axis at all times.
        return {
            "type": "translate",
            "delta": [sign * 0.065, 0],
            "selection": {"rect": [-0.1, 0.27, 1.1, 0.73]},
        }
    if profile == "fitted":
        # A stitched inset needs a very small independent adjustment. The
        # enclosing body's own deformation supplies its main movement.
        return {"type": "translate", "delta": [0, sign * 0.025]}
    if profile == "scalp":
        return {"type": "translate", "delta": [sign * 0.022, sign * 0.004]}
    if profile == "glint":
        return {"type": "translate", "delta": [sign * 0.16, -sign * 0.04]}
    if profile == "sewn":
        return {"type": "translate", "delta": [sign * 0.14, 0]}
    if profile == "pinned":
        return {"type": "rotate", "degrees": sign * _SWINGS[profile][3], "pivot": [0.5, 0.08]}
    if profile == "cord":
        return {
            "type": "translate",
            "delta": [0, sign * 0.19],
            "selection": {"center": [0.5, 0.65], "radius": 0.49, "feather": 0.28},
        }
    _, _, pin, degrees = _SWINGS[profile]
    return {
        "type": "arc",
        "degrees": sign * degrees,
        "root": [0.5, 0],
        "tip": [0.5, 1],
        "root_pin": pin,
    }


def control_map(layers, materials=None, flow=None):
    parts = []
    taken = set()
    for layer in layers:
        spec = describe(layer)
        reviewed = (materials or {}).get(layer.get("id"))
        if reviewed == "ear_wing" and "headwear" in layer.get("tags", ()):
            # Allocate the normal layered accessory controls. The native mount
            # pass replaces the provisional swing only on a confirmed ear pair.
            spec = ("头饰", spec[1] if spec else layer["name"], "fringe")
        elif reviewed in {"rigid", "flower", "chain"}:
            group, label = spec[:2] if spec else ("衣饰", layer["name"])
            spec = (
                group,
                label,
                {"rigid": "pinned", "flower": "fitted", "chain": "ribbon"}[reviewed],
            )
        if not spec:
            continue
        key = layer["id"]
        suffix = "".join(piece.capitalize() for piece in re.findall(r"[a-zA-Z0-9]+", key))
        if not suffix or len(suffix) > 45 or suffix in taken:
            suffix = suffix[:40] + hashlib.sha256(key.encode()).hexdigest()[:10]
        taken.add(suffix)
        group, label, profile = spec
        if key in (flow or {}):
            profile = "long"
            label = flow[key].get("label", label)
        parts.append(
            {
                "layer": key,
                "group": group,
                "label": label,
                "profile": profile,
                "parameter": "ParamStudio" + suffix,
            }
        )
    return parts


async def bind_parts(
    session,
    layers,
    *,
    motion_profile="lively",
    simulated=(),
    materials=None,
    flow=None,
    strips=None,
    anchored=(),
):
    swing_gain = profile_settings(motion_profile).swing_gain
    shoulder_drapes = {r["id"] for r in layers if is_shoulder_drape(r)}
    parts = control_map(layers, materials, flow)
    if not parts:
        return []
    meshes = await _base_meshes(session)
    frames = await hanging_frames(
        session,
        meshes,
        [
            p["layer"]
            for p in parts
            if p["layer"] in shoulder_drapes - set(anchored) and p["layer"] in meshes
        ],
    )
    for part in parts:
        key, profile = part["layer"], part["profile"]
        if key not in meshes or not meshes[key].get("target"):
            raise ValueError(
                f"可动部件 {key} 没有导入为可绑定网格，请检查透明度和 PSD2Live 导入报告"
            )
        mesh = meshes[key]["target"].removeprefix("mesh:")
        part["mesh"] = mesh
        segments, magnitude, pin, _ = _SWINGS[profile]
        if key in simulated or key in (flow or {}):
            magnitude = 0  # The material solver or shared hair chain already drives these vertices.
        dynamic = magnitude > 0
        # Cubism permits at most three axes on a conventional deformer.
        # Allocate two lateral segments and one vertical segment; the artist's
        # independent pose is attached below those three on a separate mount.
        swing_id = "S" + hashlib.sha256(key.encode()).hexdigest()[:10]
        if dynamic:
            directions = [
                {
                    "kind": "lateral",
                    "segments": min(2, segments),
                    "magnitude": min(0.54, magnitude * swing_gain),
                    "softness": 0.77,
                    "parallel": 0.65,
                },
                {
                    "kind": "vertical",
                    "segments": 1,
                    "magnitude": min(0.15, magnitude * 0.32 * swing_gain),
                    "softness": 0.82,
                    "parallel": 0.5,
                },
            ]
            await session.write(
                "swing",
                {
                    "id": swing_id,
                    "name": part["label"],
                    "targets": [mesh],
                    "fulcrum": frames.get(key, {}).get("fulcrum", "top"),
                    "motions": directions,
                    "offset_along": pin,
                    "physics_enabled": True,
                    "preset": "hair" if part["group"] in ("前发", "后发") else "accessory",
                },
                op="put",
            )
        await session.write(
            "swing",
            {
                "id": "P" + swing_id[1:],
                "name": part["label"] + " · 调节",
                "targets": [mesh],
                "fulcrum": "top",
                "kind": "lateral",
                "segments": 1,
                "magnitude": 0.0,
                "physics_enabled": False,
            },
            op="put",
        )
    # A dedicated local Warp preserves the generated head/body transform. Authoring
    # on the clothing mesh directly can be overridden by the compiled body deformer.
    wrapped = await _base_meshes(session)
    for part in parts:
        parent = wrapped.get(part["layer"], {}).get("parentId")
        if not parent:
            raise ValueError(f"部件 {part['layer']} 绑定后缺少父变形器")
        target = "warp:" + parent
        if part["layer"] in shoulder_drapes:
            # The cloth simulation changes this cage's coordinate system.
            # Author its control after the final simulated rest mesh exists.
            continue
        await session.write(
            "author_axis",
            {
                "parameter": {"id": part["parameter"], "name": part["label"]},
                "shapes": [
                    {
                        "target": target,
                        "value": v,
                        "operations": [
                            _operation(part["profile"], v, (strips or {}).get(part["layer"]))
                        ],
                    }
                    for v in (-1, 1)
                ],
            },
        )
    if motion_profile == "dancer":
        from .draped_physics import author_draped_physics

        await author_draped_physics(session, parts, strips=strips)
    return parts
