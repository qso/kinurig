"""Assemble registered, independently painted surfaces in motion order.

The artist or agent supplies image-space ownership, material and mount
choices as data. The original high-density expression and face plates pass
through unchanged. A source stroke can be restored only to its visible
owner. Newly uncovered pixels keep the independent backing drawing.
"""

import hashlib
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from ..models.schemas import LayoutLayer, LayoutManifest
from ..packaging.layout_manifest import write_layout_manifest
from ..packaging.psd_builder import visible_in_neutral_pose
from .cleanup import clean_alpha_haze
from .motion_plan import surface_plan
from .strand_contacts import separate_strands
from .strand_flow import _plate
from .turn_paint import reconcile_neck, restore_contacts, soften_internal_joins


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _paths(size, rings):
    """Coordinates are normalized to the full canvas, including padding."""
    mask = np.zeros(size[::-1], np.uint8)
    for ring in rings:
        points = np.asarray(ring, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 2
            or len(points) < 3
            or not np.all((points >= 0) & (points <= 1))
        ):
            raise ValueError("分件轮廓需要画布范围内的归一化坐标")
        cv2.fillPoly(mask, [np.rint(points * size * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    return mask


def _plate_path(base, rec):
    path = (base / rec["file"]).resolve()
    if not path.is_relative_to(base.resolve()) or path.suffix.lower() != ".png":
        raise ValueError("绘面文件必须位于方案目录中")
    if _sha(path) != rec["sha256"]:
        raise ValueError(f"绘面已变化，请复核 {path.name} 的位置")
    return path


def _draw(row, files, size, matte):
    path = files[row["plate"]]
    with Image.open(path) as im:
        if (
            im.width * im.height > 16_000_000
            or abs(im.width / im.height - size[0] / size[1]) > 0.01
        ):
            raise ValueError(f"{path.name} 与登记画布不匹配")
        data = np.array(im.convert("RGBA").resize(size, Image.Resampling.LANCZOS))
    if data[..., 3].min() > 240:
        raise ValueError(f"{path.name} 没有透明背景")
    data = clean_alpha_haze(data, semantic_tag=row.get("semantic", ""))
    if offset := row.get("offset"):
        shift = np.asarray(offset, dtype=float)
        if shift.shape != (2,) or not np.all(np.abs(shift) <= 0.1):
            raise ValueError("需要先配准大幅偏移的绘面")
        dx, dy = np.rint(shift * size).astype(int)
        data = cv2.warpAffine(data, np.float32([[1, 0, dx], [0, 1, dy]]), size)
    alpha = data[..., 3]
    if row.get("clip"):
        np.minimum(alpha, _paths(size, row["clip"]), out=alpha)
    if row.get("remove"):
        np.minimum(alpha, 255 - _paths(size, row["remove"]), out=alpha)
    # A registered crossing may have a second, independently drawn
    # continuation. Put it *under* the lock so its highlights cannot replace
    # the original stroke when the foreground was already complete.
    for bridge in row.get("bridges", ()):
        lower = _draw(
            {"plate": bridge["plate"], "clip": bridge["clip"], "semantic": row.get("semantic", "")},
            files,
            size,
            matte,
        )
        data = np.array(Image.alpha_composite(Image.fromarray(lower), Image.fromarray(data)))
        alpha = data[..., 3]
    # A clean patch may replace a baked-in clasp without punching the
    # clasp's silhouette into the fabric. Keep the fabric's own contour.
    for patch in row.get("backing", ()):
        if not patch.get("clip"):
            raise ValueError("底画替换需要指定遮挡范围")
        source = _draw(
            {
                "plate": patch["plate"],
                "clip": patch["clip"],
                "offset": patch.get("offset"),
                "semantic": row.get("semantic", ""),
            },
            files,
            size,
            matte,
        )
        replace = (alpha > 0) & (source[..., 3] > 8)
        if not replace.any():
            raise ValueError(f"{row['id']} 没有可用的底画交集")
        mix = source[replace, 3:4].astype(np.float32) / 255
        data[replace, :3] = np.rint(
            data[replace, :3] * (1 - mix) + source[replace, :3] * mix
        ).astype(np.uint8)
    if row.get("extend"):
        extended = _paths(size, row["extend"])
        # Small slivers between two registered drawings need colour at
        # antialiased edges. Never fill a missing surface with a flat bleed.
        more = (extended > alpha) & (alpha < 80)
        if more.any():
            distance, near = distance_transform_edt(alpha < 128, return_indices=True)
            if distance[more].max() > max(8, 0.013 * max(size)):
                raise ValueError(f"{row['id']} 超出可借色范围，需独立底画")
            data[more, :3] = data[tuple(near[:, more])][:, :3]
        np.maximum(alpha, extended, out=alpha)
    if row.get("silhouette"):
        np.minimum(alpha, matte, out=alpha)
    # Tiny islands left by a registered cut must not become false hair
    # roots. Only apply the automatic floor to single flowing hair pieces,
    # never stars, trim, split highlights or a user-provided rig.
    island = row.get("island_px")
    if island is None and row.get("flow") and row.get("material") == "hair":
        island = min(round(max(size) ** 2 * 1.2e-5), round(np.count_nonzero(alpha > 22) * 0.0025))
    if island:
        _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(alpha > 22))
        keep = stats[:, cv2.CC_STAT_AREA] >= island
        keep[0] = False
        support = cv2.dilate(keep[labels].astype(np.uint8), np.ones((5, 5), np.uint8))
        alpha[support == 0] = 0
    data[alpha == 0] = 0
    return data


def _finish_edges(entries, layers, dest, size, reference, covered, report):
    """Return a missed outline to exactly one registered drawable.

    Work from the stack deficit, never by inflating every alpha. Propagate
    ink only through connected evidence in the approved art. This will not
    grow a layer through air to collect a nearby wisp or a garment.
    """
    candidates = {s["id"]: s for s in entries if isinstance(s, dict) and s.get("edge")}
    for layer in layers:
        key = layer["id"]
        if key not in candidates:
            continue
        edge = candidates[key]["edge"]
        reach = round(edge["reach"] * max(size))
        if not 0 < reach <= max(3, round(0.025 * max(size))):
            raise ValueError(f"{key} 的边缘配准超过局部范围")
        window = _paths(size, edge["windows"]) > 128
        box = cv2.boundingRect(np.uint8(window))
        left, top, width, height = box
        region = np.s_[top : top + height, left : left + width]
        want = reference[region]
        old = covered[region]
        color = want[..., :3]
        valid = window[region] & (want[..., 3] > 18)
        if "matte_floor" in edge:
            # A white matte in an intentional cutout is not hair pigment.
            valid &= color.min(axis=2) < edge["matte_floor"]
        data = np.array(_plate(dest, layer, size))
        part = data[region]
        alpha = part[..., 3]
        # Do not pick up a second surface, even through a semitransparent edge.
        supply = valid & (old <= alpha.astype(np.int16) + 9)
        seed = np.uint8((alpha >= 100) & valid)
        for _ in range(reach):
            seed |= cv2.dilate(seed, np.ones((3, 3), np.uint8)) & supply
        take = (seed > 0) & supply & (want[..., 3].astype(np.int16) > old + 1.0)
        if not take.any():
            continue
        part[take] = want[take]
        old[take] = want[take, 3]
        x, y, r, b = Image.fromarray(data).getbbox()
        Image.fromarray(data[y:b, x:r]).save(dest / layer["image"]["path"])
        layer["image"].update(width=r - x, height=b - y)
        layer["rect"].update(left=x, top=y, width=r - x, height=b - y)
        record = report[key]
        record["returned_edge_pixels"] = int(take.sum())
        if "planning" in record:
            record["planning"] = surface_plan(layer, data[y:b, x:r, 3], record["planning"]["role"])


def _contact_guard(piece, target, coverage, reach):
    """Keep a neighbour's saturated edge off the arm when restoring line art.

    Comparing luminance alone rejects real skin outlines and still accepts
    dark costume paint. Require a coherent colour change that reaches a
    foreground cut. Leave the separate, painted arm intact at that contact.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)
    near = cv2.dilate(coverage, kernel) > 191
    delta = piece[..., :3].astype(np.int16) - target[..., :3]
    chroma = np.ptp(delta, axis=2)
    different = (piece[..., 3] > 190) & (target[..., 3] > 190) & (coverage < 96)
    strong = near & different & (chroma >= 42) & (np.max(abs(delta), axis=2) >= 58)
    if not strong.any():
        return strong
    # An isolated antialiased pixel or the normal skin outline should not
    # veto registration. Retain the antialias of true colour islands.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(strong))
    keep = stats[:, cv2.CC_STAT_AREA] >= max(3, round(0.12 * reach**2))
    keep[0] = False
    guard = cv2.dilate(np.uint8(keep[labels]), np.ones((3, 3), np.uint8))
    return (guard > 0) & different & (chroma >= 16)


def _register_ink(entries, layers, dest, size, ref, report, protected):
    """Solve the visible owner of a stroke through antialiased intersections.

    In source-over blending the derivative of the composite with respect to
    one colour is its opacity times the transparency of all higher layers.
    A contribution over one half is unique. Leave ambiguous crossings and
    hidden backing drawings unchanged, including every layer's alpha.
    """
    visible = [
        layer for layer in layers if visible_in_neutral_pose(LayoutLayer.model_validate(layer))
    ]
    limits = {s["id"]: s.get("restore", 26) for s in entries if isinstance(s, dict)}
    flat = Image.new("RGBA", size)
    for layer in reversed(visible):
        flat.alpha_composite(_plate(dest, layer, size))
    old = np.array(flat, dtype=np.float32)
    residual = (ref[..., :3].astype(np.float32) - old[..., :3]) * (old[..., 3:] / 255)
    # Alpha errors are a cutting problem. A colour adjustment cannot fill a hole.
    usable = (np.abs(ref[..., 3] - old[..., 3]) < 12) & (ref[..., 3] > 191)
    trans = np.ones(size[::-1], np.float32)
    for layer in visible:
        key = layer["id"]
        if key not in limits:
            trans *= 1 - np.asarray(_plate(dest, layer, size).getchannel("A")) / np.float32(255)
            continue
        rect = layer["rect"]
        x, y, w, h = (round(rect[a]) for a in ("left", "top", "width", "height"))
        crop = np.s_[y : y + h, x : x + w]
        file = dest / layer["image"]["path"]
        with Image.open(file) as im:
            piece = np.array(im)
        alpha = piece[..., 3] / np.float32(255)
        weight = alpha * trans[crop]
        allowed = usable[crop] & (weight >= 0.68)
        if key in protected:
            allowed &= ~protected[key][crop]
        # A partially screened edge may be a dark line on a separate
        # ornament. Limit the residual much more tightly in that region.
        cap = np.minimum(limits[key], 25 + 75 * weight**4)
        delta = residual[crop] / np.maximum(weight[..., None], 0.5)
        amount = np.abs(delta).max(axis=2)
        take = allowed & (amount >= 1.5) & (amount <= cap)
        if take.any():
            rgb = piece[take, :3].astype(np.float32) + delta[take]
            piece[take, :3] = np.clip(np.rint(rgb), 0, 255)
            Image.fromarray(piece).save(file)
            report[key]["registered_edge_pixels"] = int(take.sum())
        trans[crop] *= 1 - alpha


def _assemble(sheet, files, dest, path):
    from ..pipeline import write_json
    from ..rigging.material_motion import read_materials

    doc = json.loads(path.read_bytes())
    size = tuple(doc["canvas"][k] for k in ("width", "height"))
    originals = {r["id"]: r for r in doc["layers"] if r.get("id") and not r.get("reference")}
    face_width = next(
        (r["rect"]["width"] for r in originals.values() if r.get("tags") == ["face"]),
        min(size) * 0.12,
    )
    references = [r for r in doc["layers"] if r.get("reference")]
    if len(references) != 1:
        raise ValueError("需要唯一的确认原画")
    ref = np.asarray(_plate(dest, references[0], size))
    covered = np.zeros(size[::-1], np.uint8)
    labels, materials, locks, report, protected = {}, {}, {}, {}, {}
    hair_plates = {}
    layers, used = [], set()
    prior = read_materials(doc["layers"], dest)
    for n, spec in enumerate(reversed(sheet["stack"])):
        key = spec if isinstance(spec, str) else spec["id"]
        if key in used:
            raise ValueError(f"重复绘面 {key}")
        used.add(key)
        if isinstance(spec, str):
            row = originals[key]
            layers.append(row)
            if key in prior:
                materials[key] = prior[key]
            if not visible_in_neutral_pose(LayoutLayer.model_validate(row)):
                continue
            alpha = np.asarray(_plate(dest, row, size).getchannel("A"))
        else:
            data = _draw(spec, files, size, ref[..., 3])
            alpha = data[..., 3]
            box = Image.fromarray(data).getbbox()
            if not box or np.count_nonzero(alpha >= 64) < 5:
                raise ValueError(f"{key} 无有效绘面")
            x, y, r, b = box
            piece = data[y:b, x:r]
            # Only fully visible ink can inherit the approved line. The
            # underside or a partly occluded seam retains its own colours.
            allow = (covered[y:b, x:r] <= 2) & (piece[..., 3] >= 248)
            target = ref[y:b, x:r]
            allow &= target[..., 3] >= 248
            gap = np.max(np.abs(piece[..., :3].astype(np.int16) - target[..., :3]), axis=2)
            limit = spec.get("restore", 26)
            if not 0 <= limit <= 255:
                raise ValueError("原画取色差阈值应在 0 至 255")
            update = allow & (gap <= limit)
            if limit and spec["material"] == "hair" and {"hair", "back"} <= set(spec["tags"]):
                hair_plates[key] = x, y, piece.copy(), covered[y:b, x:r].copy()
            if spec["material"] == "skin":
                region = np.s_[y:b, x:r]
                guard = _contact_guard(
                    piece, target, covered[region], max(3, round(max(size) * 0.004))
                )
                if guard.any():
                    protected[key] = np.zeros(covered.shape, bool)
                    protected[key][region] = guard
                    update &= ~guard
            piece[update, :3] = target[update, :3]
            file = f"parts/surface-{sheet['manifest_sha256'][:12]}-{n:04d}.png"
            if (dest / file).exists():
                raise ValueError(f"分件文件重名 {file}")
            Image.fromarray(piece).save(dest / file)
            row = {
                "name": key,
                "id": key,
                "group": spec["group"],
                "tags": spec["tags"],
                "image": {"path": file, "width": r - x, "height": b - y},
                "rect": {"left": x, "top": y, "width": r - x, "height": b - y},
            }
            layers.append(row)
            materials[key] = spec["material"]
            labels[key] = spec["label"]
            report[key] = {
                "plate": spec["plate"],
                "source_pixels": int(update.sum()),
                "hidden_pixels": int(((piece[..., 3] >= 64) & (covered[y:b, x:r] >= 220)).sum()),
                "unresolved_pixels": int((allow & (gap > max(20, limit))).sum()),
            }
            if key in protected:
                report[key]["protected_contact_pixels"] = int(protected[key].sum())
            if flow := spec.get("flow"):
                if not {"hair", "back"} <= set(row["tags"]) or flow["role"] not in (
                    "lock",
                    "curl",
                    "mantle",
                ):
                    raise ValueError(f"{key} 的后发导线与标签不一致")
                locks[key] = {**flow, "label": spec["label"], "length": b - y}
            if spec.get("role"):
                report[key]["planning"] = surface_plan(row, piece[..., 3], spec["role"])
        covered = covered + np.rint((255 - covered) * (alpha.astype(float) / 255)).astype(np.uint8)
    _finish_edges(sheet["stack"], layers, dest, size, ref, covered, report)
    _register_ink(sheet["stack"], layers, dest, size, ref, report, protected)
    soften_internal_joins(layers, dest, report, hair_plates)
    restore_contacts(layers, dest, hair_plates, max(3, round(0.08 * face_width)), report)
    neck_joins = reconcile_neck(layers, dest, size, report)
    for key, evidence in neck_joins.items():
        report[key]["neck_join"] = evidence
    drawn_from_source = {k for k, v in report.items() if v["plate"] == "source"}
    for key, evidence in separate_strands(layers, dest, registered=drawn_from_source).items():
        report[key]["strand_edge"] = evidence
    from .articulation import articulate
    from .strip_sections import section_strips

    anatomy = articulate(
        sheet.get("articulation", {}), layers, dest, materials, labels, doc["canvas"]
    )
    strips = section_strips(sheet["stack"], layers, dest, materials, labels, doc["canvas"])
    for layer in layers:
        if layer["id"] in locks:
            locks[layer["id"]]["length"] = layer["rect"]["height"]
    dropped = originals.keys() - used
    if dropped != set(sheet["replace"]):
        raise ValueError(f"需确认全部被替换的绘面 {sorted(dropped ^ set(sheet['replace']))}")
    if not {p["parent"] for p in locks.values()} <= locks.keys():
        raise ValueError("后发挂点不在本次分件内")
    doc["layers"] = references + layers[::-1]
    # Old parent and child proofs do not attest to a new cut. Keep them
    # with the original job and emit only the new provenance here.
    for filename in ("ownership-fixes", "rear-curtain-fidelity", "hair-flow", "part-plan"):
        (dest / f"{filename}.json").unlink(missing_ok=True)
    split = dest / "split-fidelity.json"
    if split.exists():
        proof = json.loads(split.read_bytes())
        if isinstance(proof.get("parents"), dict):
            proof["parents"] = {
                k: v for k, v in proof["parents"].items() if k in used and k not in report
            }
            write_json(split, proof)
        else:
            split.unlink()
    source = dest / "source-paint.json"
    if source.exists():
        proof = json.loads(source.read_bytes())
        write_json(
            source,
            {
                k: v
                for k, v in proof.items()
                if k not in originals or (k in used and k not in report)
            },
        )
    if locks:
        write_json(dest / "hair-flow.json", {"format": "rear-locks", "version": 1, "layers": locks})
    write_json(dest / "motion-materials.json", materials)
    read_materials(doc["layers"], dest)
    plan = {
        "format": "motion-surfaces",
        "version": 1,
        "plan": sheet,
        "labels": labels,
        "layers": report,
        "strips": strips,
        "articulation": anatomy,
    }
    write_json(dest / "motion-surfaces.json", plan)
    write_layout_manifest(LayoutManifest.model_validate(doc), path)


def assemble_surfaces(manifest: Path, plan: Path, out: Path):
    """Build a separate revision. All paths and source fingerprints are checked first."""
    from ..pipeline import import_layout

    sheet = json.loads(plan.read_bytes())
    if sheet.get("format") != "surface-plan" or sheet.get("version") != 1:
        raise ValueError("需要分件方案 surface-plan v1")
    if sheet["manifest_sha256"] != _sha(manifest):
        raise ValueError("分件方案属于另一版布局，请重新配准")
    if out.exists():
        raise FileExistsError(out)
    files = {k: _plate_path(plan.parent, rec) for k, rec in sheet["plates"].items()}
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        dest = Path(td) / "editable"
        path = import_layout(manifest, dest)
        _assemble(sheet, files, dest, path)
        dest.rename(out)
    return out / "layout_manifest.json"
