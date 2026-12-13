"""Return stray pigment from a broad garment pass to its independently painted attachment."""

import hashlib
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops

from ..models.schemas import LayoutManifest
from ..packaging.psd_builder import visible_in_neutral_pose
from ..qa.split_fidelity import matte_errors


def _side(row):
    return next((tag for tag in row.tags if tag in {"left", "right"}), None)


def _kind(row):
    group = (row.group or "").split("/")
    if row.variant or not row.id or not _side(row) or "ribbon" not in row.tags:
        return None
    if "ShoulderSilk" in group:
        return "carrier"
    if group[-2:] == ["Clothes", "SwingRibbon"] and "bottom" in row.tags:
        return "garment"
    return None


def _pixels(path):
    with Image.open(path) as image:
        return hashlib.sha256(image.convert("RGBA").tobytes()).hexdigest()


def _parts(manifest, layout):
    size = layout.canvas.width, layout.canvas.height
    out, neutral, other = {}, Image.new("RGBA", size), Image.new("L", size)
    reference = None
    groups = {g.path: g for g in layout.groups}
    for row in layout.layers:
        if not row.reference and not visible_in_neutral_pose(row):
            continue
        x, y, w, h = (
            round(v) for v in (row.rect.left, row.rect.top, row.rect.width, row.rect.height)
        )
        path = manifest.parent / row.image.path
        with Image.open(path) as im:
            native = (w, h) == im.size
            plate = im.convert("RGBA").resize((max(1, w), max(1, h)), Image.Resampling.LANCZOS)
        if row.reference:
            if reference is None:
                reference = Image.new("RGBA", size)
                reference.alpha_composite(plate, (x, y))
            continue
        opacity = row.opacity
        group = (row.group or "").split("/")
        for depth in range(1, len(group) + 1):
            g = groups.get("/".join(group[:depth]))
            if g:
                opacity *= g.opacity if g.visible else 0
        if opacity != 1:
            plate.putalpha(plate.getchannel("A").point(lambda a, o=opacity: round(a * o)))
        neutral.alpha_composite(plate, (x, y))
        kind = _kind(row)
        if (
            kind
            and native
            and opacity == 1
            and x >= 0
            and y >= 0
            and x + w <= size[0]
            and y + h <= size[1]
        ):
            out[row.id] = (row, np.array(plate), x, y)
        else:
            box = (x, y, x + w, y + h)
            other.paste(ImageChops.lighter(other.crop(box), plate.getchannel("A")), (x, y))
    return out, neutral, reference, np.asarray(other)


def _components(alpha):
    _, ids, stats, _ = cv2.connectedComponentsWithStats(
        (alpha > 0).astype(np.uint8), connectivity=8
    )
    mass = np.bincount(ids.ravel(), weights=alpha.ravel(), minlength=len(stats))
    return ids, stats, mass


def _coverage(mask, alpha, dist, radius):
    weight = alpha[mask].astype(np.float32)
    dd = dist[mask]
    total = max(1, float(weight.sum()))
    return (float(weight[dd == 0].sum()) / total, float(weight[dd <= radius].sum()) / total)


def _fidelity(original, composed, changed):
    worst, _ = matte_errors(original, composed)
    fg = ImageChops.lighter(original.getchannel("A"), composed.getchannel("A")).point(
        lambda a: 255 if a > 32 else 0
    )

    def summary(mask):
        hist = worst.histogram(mask)
        n = sum(hist)
        return {
            "pixels": n,
            "both_mattes_match_within_20_pct": round(100 * sum(hist[:21]) / max(n, 1), 5),
            "both_mattes_mean_max_rgb_error": round(
                sum(i * v for i, v in enumerate(hist)) / max(n, 1), 5
            ),
        }

    return {"whole_foreground": summary(fg), "changed_coordinates": summary(changed)}


def _local_distance(owner, dx, dy, shape, radius):
    # Embed both plates on their union on the same pixel lattice; a 5px tolerated edge
    # never turns into permission to move paint beyond the drawable's registered rect.
    height, width = shape
    x0, y0 = min(0, dx), min(0, dy)
    x1, y1 = max(owner.shape[1], dx + width), max(owner.shape[0], dy + height)
    layer = np.ones((y1 - y0 + 2, x1 - x0 + 2), np.uint8)
    layer[1 - y0 : 1 - y0 + owner.shape[0], 1 - x0 : 1 - x0 + owner.shape[1]] = owner[..., 3] <= 4
    distance = cv2.distanceTransform(layer, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    crop = distance[1 + dy - y0 : 1 + dy - y0 + height, 1 + dx - x0 : 1 + dx - x0 + width]
    yy, xx = np.ogrid[0:height, 0:width]
    fits = (yy + dy >= 0) & (yy + dy < owner.shape[0]) & (xx + dx >= 0) & (xx + dx < owner.shape[1])
    return np.where(fits, crop, radius + 1), fits


def _detail_support(original, guide, alpha, x, y, radius):
    # Coincident silhouettes alone do not establish ownership of a loose brooch or
    # strand. Its distinctive strokes must also appear on the independently isolated
    # shoulder silk. Compare visible edges on a neutral matte, allowing antialiasing.
    margin = max(4, 2 * radius)
    h, w = alpha.shape
    box = (
        max(0, x - margin),
        max(0, y - margin),
        min(original.width, x + w + margin),
        min(original.height, y + h + margin),
    )
    l, t, r, b = box
    area = np.zeros((b - t, r - l), np.uint8)
    area[y - t : y - t + h, x - l : x - l + w] = alpha > 12
    zone = cv2.dilate(area, np.ones((5, 5), np.uint8)) > 0

    def edges(plate):
        aa = plate[..., 3:] / np.float32(255)
        on_gray = (plate[..., :3] * aa + 108 * (1 - aa)).astype(np.uint8)
        return cv2.Canny(cv2.cvtColor(on_gray, cv2.COLOR_RGB2GRAY), 19, 47) > 0

    original_edges = edges(np.asarray(original.crop(box))) & zone
    guide_edges = edges(guide[t:b, l:r])
    count = int(original_edges.sum())
    distance = cv2.distanceTransform((~guide_edges).astype(np.uint8), cv2.DIST_L2, 5)
    fraction = float((distance[original_edges] <= max(1.5, radius / 2)).mean()) if count else 0.0
    return {"source_edge_pixels": count, "source_edges_on_independent_carrier": round(fraction, 5)}


def _transfer(donor, carrier, mask, coords, source_above=True):
    _row, paint, x, y = donor
    _target, cloth, u, v = carrier
    yy, xx = np.nonzero(mask)
    if not len(yy):
        return
    l, t, r, b = int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)
    where = np.s_[t:b, l:r]
    patch = np.where(mask[where][..., None], paint[where], 0).astype(np.uint8)
    dst = np.s_[y - v + t : y - v + b, x - u + l : x - u + r]
    under, top = Image.fromarray(cloth[dst]), Image.fromarray(patch)
    cloth[dst] = np.asarray(
        Image.alpha_composite(under, top) if source_above else Image.alpha_composite(top, under)
    )
    paint[mask] = 0
    coords[y + t : y + b, x + l : x + r] |= mask[where]


def needs_waist_guides(manifest):
    layout = LayoutManifest.model_validate_json(Path(manifest).read_bytes())
    for carrier in (r for r in layout.layers if _kind(r) == "carrier"):
        bands = [r for r in layout.layers if _kind(r) == "garment" and _side(r) == _side(carrier)]
        large = any(r.rect.height > 0.65 * carrier.rect.height for r in bands)
        if large and any(
            r.rect.height < 0.40 * carrier.rect.height
            and r.rect.top > carrier.rect.top + 0.18 * carrier.rect.height
            for r in bands
        ):
            return True
    return False


def repair_drapery_ownership(manifest: Path, *, sleeve_guides=None, waist_guides=None):
    """Consolidate only unsupported fragments proven to coincide with an independent sleeve.

    A rooted waistband and an intact accessory are legitimate separate drawables. A
    detached fragment from the *broad* clothes decomposition has no attachment of its
    own. Require unique geometric coverage from the separate sleeve decomposition.
    """
    from ..pipeline import write_json

    manifest = Path(manifest)
    layout = LayoutManifest.model_validate_json(manifest.read_bytes())
    if not any(_kind(r) == "carrier" for r in layout.layers) or not any(
        _kind(r) == "garment" for r in layout.layers
    ):
        return None
    root = manifest.parent
    report_path = root / "drapery-ownership.json"
    current_paths = {r.id: root / r.image.path for r in layout.layers if r.id}
    if report_path.exists():
        prev = json.loads(report_path.read_bytes())
        hashes = prev.get("published_layout_rgba_sha256", {})
        if (
            hashes
            and not set(prev.get("removed_layer_ids", [])) & current_paths.keys()
            and all(
                k in current_paths and _pixels(current_paths[k]) == digest
                for k, digest in hashes.items()
            )
        ):
            return prev
    plates, before, original, other = _parts(manifest, layout)
    if original is None:
        return None
    size = before.size
    coords = np.zeros(size[::-1], bool)
    radius = max(3, round(min(size) * 0.003))
    carriers = [p for p in plates.values() if _kind(p[0]) == "carrier"]
    index = {r.id: i for i, r in enumerate(layout.layers) if r.id}
    source = {p[0].id: p[1].copy() for p in plates.values()}
    moves, removed = [], []
    unresolved = [
        {
            "layer": row.id,
            "reason": "semantic drapery requires its native registered RGBA and visible neutral opacity to confirm ownership",
        }
        for row in layout.layers
        if _kind(row) and visible_in_neutral_pose(row) and row.id not in plates
    ]
    by_carrier = {p[0].id: np.zeros(p[1].shape[:2], bool) for p in carriers}
    independent = {}
    if sleeve_guides:
        from .anatomy import read_pass

        independent = {
            p[0].id: read_pass(
                sleeve_guides, 3 if _side(p[0]) == "right" else 4, size, semantic_tag="sheer_fabric"
            )
            for p in carriers
        }
    for donor in plates.values():
        row, tile, x, y = donor
        if _kind(row) != "garment" or not tile[..., 3].any():
            continue
        possible = [c for c in carriers if _side(c[0]) == _side(row)]
        if len(possible) != 1:
            if possible:
                unresolved.append(
                    {"layer": row.id, "reason": "multiple same-side shoulder attachments"}
                )
            continue
        carrier = possible[0]
        target, cloth, u, v = carrier
        alpha = tile[..., 3].copy()
        dist, fits = _local_distance(source[target.id], x - u, y - v, alpha.shape, radius)
        ids, stats, mass = _components(alpha)
        biggest = int(np.argmax(mass[1:]) + 1)
        exact, near = _coverage(alpha > 0, alpha, dist, radius)
        significant = sum(mass[1:] > max(8 * 255, 0.011 * mass.sum()))
        small = mass.sum() < 0.16 * float(source[target.id][..., 3].sum())
        low = y > v + 0.18 * cloth.shape[0]
        whole = near >= 0.972 and exact > 0.64 and small and low and significant >= 2
        detail = {}
        if whole and target.id in independent:
            detail = _detail_support(original, independent[target.id], alpha, x, y, radius)
        if whole and (
            detail.get("source_edge_pixels", 0) < 12
            or detail.get("source_edges_on_independent_carrier", 0) < 0.80
        ):
            unresolved.append(
                {
                    "layer": row.id,
                    "carrier": target.id,
                    "reason": "visible ornament strokes not corroborated on independent silk painting",
                    **detail,
                }
            )
            continue
        if small and low and near > 0.9 and significant < 2:
            unresolved.append(
                {
                    "layer": row.id,
                    "carrier": target.id,
                    "reason": "intact silhouette could be independently mounted",
                    "visible_pixels": int((alpha > 8).sum()),
                }
            )
            continue
        # Islands belong to a different attachment only when almost all their visible
        # density is supported there. Preserve every other edge on the broad rooted band.
        take = np.zeros(alpha.shape, bool)
        islands = []
        for k in range(1, len(stats)):
            if k == biggest and not whole:
                continue
            sx, sy, w, h, area = map(int, stats[k])
            crop = np.s_[sy : sy + h, sx : sx + w]
            island = ids[crop] == k
            ec, nc = _coverage(island, alpha[crop], dist[crop], radius)
            if (whole or ec >= 0.4 and nc >= 0.90) and np.all(fits[crop][island]):
                take[crop] |= island
                islands.append(
                    {
                        "source_rect": [x + sx, y + sy, w, h],
                        "pixels": area,
                        "alpha_mass": int(mass[k]),
                        "exact_coverage": round(ec, 5),
                        "near_coverage": round(nc, 5),
                    }
                )
        if not take.any():
            continue
        _transfer(donor, carrier, take, coords, index[row.id] > index[target.id])
        yy, xx = np.nonzero(take)
        by_carrier[target.id][y - v + yy, x - u + xx] = True
        gone = not tile[..., 3].any()
        if gone:
            removed.append(row.id)
        moves.append(
            {
                "fragment": row.id,
                "carrier": target.id,
                "decision": "retire_fragment" if gone else "retain_rooted_band",
                "cleared_pixels": int(take.sum()),
                "cleared_alpha_mass": int(alpha[take].sum()),
                "near_coverage": round(near, 5),
                "exact_coverage": round(exact, 5),
                "components": islands,
                **detail,
            }
        )
    # Where nothing else was painted, the approved RGBA is the exact contribution
    # of the one registered carrier, including the flower or gold stitch now on it.
    for cr, cloth, u, v in carriers:
        region = np.s_[v : v + cloth.shape[0], u : u + cloth.shape[1]]
        valid = by_carrier[cr.id] & (other[region] == 0)
        for pr, paint, x, y in plates.values():
            if pr.id == cr.id or not paint[..., 3].any():
                continue
            l, t, r, b = (
                max(u, x),
                max(v, y),
                min(u + cloth.shape[1], x + paint.shape[1]),
                min(v + cloth.shape[0], y + paint.shape[0]),
            )
            if l < r and t < b:
                valid[t - v : b - v, l - u : r - u] &= paint[t - y : b - y, l - x : r - x, 3] == 0
        cloth[valid] = np.asarray(original)[region][valid]
    crossings, attached = [], []
    if sleeve_guides and waist_guides:
        from .waist_silk import correct_crossing, reclaim_attached_strokes

        for donor in plates.values():
            row, tile, x, y = donor
            candidates = [
                c
                for c in carriers
                if _side(c[0]) == _side(row) and row.rect.height > 0.65 * c[0].rect.height
            ]
            if _kind(row) != "garment" or row.id in removed or len(candidates) != 1:
                continue
            target = candidates[0]
            waist_over = index[row.id] > index[target[0].id]
            pair_other = other.copy()
            for pr, c, ox, oy in plates.values():
                if pr.id not in (row.id, target[0].id):
                    alias = pair_other[oy : oy + c.shape[0], ox : ox + c.shape[1]]
                    np.maximum(alias, c[..., 3], out=alias)
            pair = (
                donor,
                target,
                size,
                sleeve_guides,
                waist_guides,
                original,
                pair_other,
                waist_over,
            )
            check = correct_crossing(*pair)
            if not check:
                continue
            if "mask" in check:
                mask, l, t = check.pop("mask")
                coords[t : t + mask.shape[0], l : l + mask.shape[1]] |= mask
            if check.get("status") == "review" or check.get("unexplained_visible_pixels", 0):
                unresolved.append(check.copy())
            crossings.append(check)
            if check.get("status") != "review":
                spurs = reclaim_attached_strokes(*pair)
                if spurs:
                    mask, l, t = spurs.pop("mask")
                    coords[t : t + mask.shape[0], l : l + mask.shape[1]] |= mask
                    attached.append(spurs)
    affected, asset_hash, rgba_hash = {}, {}, {}
    for ident, (row, tile, x, y) in plates.items():
        edit = np.any(tile != source[ident], axis=2)
        if not edit.any():
            continue
        path = root / row.image.path
        # Revisions can share previous artwork through hard links. Install the new
        # file by rename, so an edit never changes the older job's approved texture.
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as fh:
            staging = Path(fh.name)
        try:
            Image.fromarray(tile).save(staging)
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)
        yy, xx = np.where(edit)
        affected[ident] = {
            "path": row.image.path,
            "rect": [x, y, tile.shape[1], tile.shape[0]],
            "changed_pixels": int(edit.sum()),
            "changed_source_bounds": [
                int(x + xx.min()),
                int(y + yy.min()),
                int(x + xx.max() + 1),
                int(y + yy.max() + 1),
            ],
        }
        if ident not in removed:
            asset_hash[ident] = hashlib.sha256(path.read_bytes()).hexdigest()
            rgba_hash[ident] = hashlib.sha256(tile.tobytes()).hexdigest()
    if removed:
        raw = json.loads(manifest.read_bytes())
        raw["layers"] = [r for r in raw["layers"] if r.get("id") not in removed]
        write_json(manifest, raw)
        layout = LayoutManifest.model_validate(raw)
    _, after, _, _ = _parts(manifest, layout) if affected else ({}, before, None, None)
    changed = Image.fromarray(coords)
    probe = {
        "before": _fidelity(original, before, changed),
        "after": _fidelity(original, after, changed),
    }
    missed = int(np.count_nonzero(np.asarray(matte_errors(before, after)[0]) > 20))
    if (
        missed
        and probe["after"]["changed_coordinates"]["both_mattes_mean_max_rgb_error"]
        > probe["before"]["changed_coordinates"]["both_mattes_mean_max_rgb_error"] + 1
    ):
        unresolved.append(
            {
                "reason": "reconstruction changed across intermediate foreground on either matte",
                "pixels_over_20": missed,
            }
        )
    report = {
        "version": 1,
        "status": "review" if unresolved else "pass",
        "removed_layer_ids": removed,
        "transfers": moves,
        "crossing_underpaint": crossings,
        "attached_strokes": attached,
        "unexplained_residuals": unresolved,
        "changed_layers": affected,
        "source_restack": probe,
        "restack_changed_more_than_20_pixels": missed,
        "published_layout_assets_sha256": asset_hash,
        "published_layout_rgba_sha256": rgba_hash,
    }
    write_json(report_path, report)
    return report
