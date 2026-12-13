"""Measure bilateral outward offsets in front-view painted footwear at rest."""

import numpy as np
from PIL import Image

from ..models.schemas import LayoutManifest


def assess_stance(manifest_path, intent):
    layout = LayoutManifest.model_validate_json(manifest_path.read_bytes())
    feet = []
    for layer in layout.layers:
        if layer.reference or "foot" not in layer.tags or not layer.visible:
            continue
        with Image.open(manifest_path.parent / layer.image.path) as image:
            mask = np.asarray(image.convert("RGBA").getchannel("A")) > 100
        y, x = np.nonzero(mask)
        if x.size < 32 or np.ptp(y) < 8 or np.ptp(x) < 3:
            continue
        centers = []
        for fraction in (0.2, 0.87):
            rows = np.clip(
                y.min() + np.rint(np.ptp(y) * (fraction + np.array([-0.02, 0, 0.02]))).astype(int),
                0,
                mask.shape[0] - 1,
            )
            spans = [np.flatnonzero(mask[row]) for row in rows]
            centers.append(
                float(np.median([(s[0] + s[-1]) / 2 for s in spans if s.size]))
                if all(s.size for s in spans)
                else None
            )
        if None in centers:
            continue
        scale = layer.rect.width / mask.shape[1]
        if float(np.ptp(x)) * scale < 1:
            continue
        dx = (centers[1] - centers[0]) * scale
        feet.append(
            {
                "layer": layer.id,
                "ankle_center_x": layer.rect.left + centers[0] * scale,
                "toe_offset_px": round(dx, 2),
                "foot_width_px": round(float(np.ptp(x)) * scale, 2),
            }
        )
    if len(feet) != 2:
        return {"status": "not_applicable", "reason": "需要两只可辨且独立的中性脚部"}
    feet.sort(key=lambda f: f["ankle_center_x"])
    for side, foot in zip((-1, 1), feet, strict=True):
        foot["outward_width_fraction"] = round(
            side * foot["toe_offset_px"] / foot["foot_width_px"], 3
        )
    strong = all(x["outward_width_fraction"] > 0.30 for x in feet)
    result = {
        "status": "review" if strong and intent == "balanced" else "measured",
        "intent": intent,
        "feet": feet,
        "bilateral_outward_offset": strong,
        "metric": "脚部轮廓高度 20% 至 87% 的截面中心横移，以各自脚部宽度归一化。双侧同时向外超过 30% 时复核平衡正面站姿。",
    }
    if result["status"] == "review":
        result["art_request"] = {
            "operation": "review_neutral_stance",
            "instructions": "对照中性原画检查双脚朝向。如果确认外八与设定不符，请按原视角分别重画鞋头与小腿，保留鞋饰、承重和膝部接缝。",
            "layout": manifest_path.name,
            "references": [layer.image.path for layer in layout.layers if layer.reference],
            "layers": [
                {"id": layer.id, "image": layer.image.path, "rect": layer.rect.model_dump()}
                for layer in layout.layers
                if not layer.reference and {"leg", "foot"}.intersection(layer.tags)
            ],
            "return": "art_refinements/stance/{leg_l.png,leg_r.png,stance.json}",
        }
    return result
