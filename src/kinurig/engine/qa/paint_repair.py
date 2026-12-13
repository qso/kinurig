"""Conservatively remove confirmed accessory copies from a generated backing."""

import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from ..artprep.registered_cuts import _underpaint
from ..models.schemas import LayoutManifest
from .duplicate_paint import audit_duplicate_paint
from .visual_qa import audit_layout


def _correct(lower, upper, folder):
    # Register the upper art in the native grid of the backing including a high-density parent.
    la, ua = lower.rect, upper.rect
    if la.width * la.height < 1.4 * ua.width * ua.height:
        return None
    with Image.open(folder / lower.image.path) as image:
        base = np.array(image.convert("RGBA"))
    with Image.open(folder / upper.image.path) as image:
        up = image.convert("RGBA")
    sx, sy = up.width / ua.width, up.height / ua.height
    matrix = (
        la.width * sx / base.shape[1],
        0,
        (la.left - ua.left) * sx,
        0,
        la.height * sy / base.shape[0],
        (la.top - ua.top) * sy,
    )
    reg = np.asarray(
        up.transform(
            (base.shape[1], base.shape[0]),
            Image.Transform.AFFINE,
            matrix,
            resample=Image.Resampling.BILINEAR,
        )
    )
    ink = reg[..., 3] > 200
    inside = ink & (base[..., 3] > 200)
    if inside.sum() < 24 or inside.sum() < 0.9 * ink.sum():
        return None
    diff = np.abs(base[..., :3][inside].astype(np.int16) - reg[..., :3][inside]).max(axis=1)
    if np.mean(diff <= 24) < 0.85 or np.count_nonzero((base[..., 3] > 128) & ~ink) < 100:
        return None
    # Preserve the original alpha and the visible backing outside the confirmed accessory.
    fill = _underpaint(base, (reg[..., 3] > 125).astype(np.uint8) * 255)
    region = reg[..., 3] > 125
    base[..., :3][region] = fill[region]
    return Image.fromarray(base)


def repair_generated_duplicates(manifest, rounds):
    from ..pipeline import write_json

    if not rounds:
        return
    initial = audit_duplicate_paint(manifest)
    if not initial["suspects"]:
        return
    layout = LayoutManifest.model_validate_json(manifest.read_bytes())
    by_id = {entry.id or entry.name: entry for entry in layout.layers}
    folder = manifest.parent
    records = []
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        review = Path(tmp)
        old = audit_layout(manifest, review, 0)
        previous = initial
        for _ in range(rounds):
            improved = False
            for pair in previous["suspects"]:
                if pair["evidence"] != "accessory_painted_on_backing":
                    continue
                lower, upper = by_id[pair["lower"]], by_id[pair["upper"]]
                proposal = _correct(lower, upper, folder)
                if proposal is None:
                    continue
                path = folder / lower.image.path
                backup = path.read_bytes()
                accepted = False
                try:
                    proposal.save(path, format="PNG")
                    current = audit_duplicate_paint(manifest)
                    new = audit_layout(manifest, review, 0)
                    old_pairs = {(s["lower"], s["upper"]) for s in previous["suspects"]}
                    new_pairs = {(s["lower"], s["upper"]) for s in current["suspects"]}
                    neutral = lambda r: r.get("restack_foreground_match_pct")
                    if neutral(old) is None or neutral(new) is None:
                        continue
                    if (
                        new_pairs < old_pairs
                        and neutral(new) >= neutral(old) - 0.02
                        and all(
                            p["match_pct"]
                            >= old["visible_region_match"].get(region, p)["match_pct"] - 0.2
                            for region, p in new["visible_region_match"].items()
                        )
                    ):
                        records.append(
                            {
                                "backing": lower.id,
                                "accessory": upper.id,
                                "foreground_before_pct": neutral(old),
                                "foreground_after_pct": neutral(new),
                            }
                        )
                        old, previous, improved, accepted = new, current, True, True
                finally:
                    if not accepted:
                        path.write_bytes(backup)
                if accepted:
                    break
            if not improved:
                break
    write_json(
        folder / "ownership-fixes.json",
        {"corrected": records, "remaining": audit_duplicate_paint(manifest)["suspects"]},
    )
