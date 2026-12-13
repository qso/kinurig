"""Probe the exported Cubism drawables, independently of the authoring preview.

A texture seam is the set of points that are painted on *both* pieces.
Transport the same neutral points through both triangle meshes at 60 Hz.
A tip can travel a long way without producing a single pixel of seam slip.
"""

from itertools import pairwise

import numpy as np
from PIL import Image


def plan(features):
    """Only registered material joins belong here. Loose cuffs do not weld to skin."""
    groups = {}
    seams = []
    for side, arm in features.get("skeleton", {}).get("registered_arm_anchors", {}).items():
        segments = arm.get("segments", [])
        if len(segments) != 3:
            continue
        groups[side] = segments
        for pair, width in zip(pairwise(segments), arm["blend_px"], strict=True):
            seams.append({"kind": "arm", "pair": list(pair), "width": width})
    bust = features.get("bust_physics", {})
    panels = bust.get("surfaces", {})
    if panels and bust.get("axes"):
        groups["bust"] = list(panels)
    ribbons = features.get("material_motion", {}).get("streamers", {})
    for mesh, row in ribbons.items():
        members = row.get("members", [])
        if len(members) < 2 or mesh != members[0]:
            continue
        for pair in pairwise(members):
            width = min(ribbons[k]["guide"]["width_px"] for k in pair)
            seams.append({"kind": "ribbon", "pair": list(pair), "width": width})
    if not groups and not seams:
        return {}
    expected = features.get("part_groups", {})
    return {
        "groups": groups,
        "parents": {k: expected.get(k, {}).get("part") for ids in groups.values() for k in ids},
        "seams": seams,
        "axes": bust.get("axes", []) if "bust" in groups else [],
        "excursion": {
            k: row["excursion_px"] for k, row in panels.items() if row.get("excursion_px")
        },
    }


INSTALL = r"""
({groups,seams,axes})=>{
 const m=subject,u=m.getPixelsPerUnit();
 const ids = Array.from({length:m.getDrawableCount()},(_,i)=>m.getDrawableId(i).getString().s);
 const wanted = new Set([...Object.values(groups).flat(),...seams.flatMap(s=>s.pair)]);
 const drawables = [...wanted].map(id=>{
    const i=ids.indexOf(id);
    if(i<0) throw Error("导出模型缺少 "+id);
    const p=m.getDrawableParentPartIndex(i);
    return {id,i,part:p<0?null:m.getPartId(p).getString().s,
            tex:m.getDrawableTextureIndex(i),uv:Array.from(m.getDrawableVertexUvs(i)),
            tri:Array.from(m.getDrawableVertexIndices(i))};
 });
 const frame=()=>drawables.map(({i})=>Array.from(m.getDrawableVertexPositions(i),v=>v*u));
 const tracks=[];
 window.sampleBindings=()=>{tracks.push(frame())};
 window.reviewBindings=()=>{
    const names=Array.from({length:m.getParameterCount()},(_,i)=>m.getParameterId(i).getString().s);
    const current=names.map((_,i)=>m.getParameterValueByIndex(i));
    const defaults=names.map((_,i)=>m.getParameterDefaultValue(i));
    const pose=values=>{
      values.forEach((v,i)=>m.setParameterValueByIndex(i,v));
      m.update();return frame();
    };
    const rest=pose(defaults),response={};
    for(const name of axes){
      const i=names.indexOf(name);
      if(i<0) throw Error("导出模型缺少参数 "+name);
      response[name]=[m.getParameterMinimumValue(i),m.getParameterMaximumValue(i)].map(v=>{
        const target=defaults.slice();target[i]=v;
        return pose(target);
      });
    }
    pose(current);
    return {drawables,rest,tracks,response};
 };
}
"""


def _opaque(row, vertices, atlas, step):
    """Return vertex indices and barycentric weights for the visible texels."""
    uv = np.asarray(row["uv"]).reshape(-1, 2)
    height, width = atlas.shape
    lookup = {}
    for tri in np.asarray(row["tri"]).reshape(-1, 3):
        pts = vertices[tri] / step
        a, b = pts[1:] - pts[0]
        det = a[0] * b[1] - a[1] * b[0]
        if abs(det) < 1e-8:
            continue
        x, y = np.ceil(pts.min(0)).astype(int)
        r, d = np.floor(pts.max(0)).astype(int)
        if r < x or d < y:
            continue
        grid = np.indices((r - x + 1, d - y + 1)).reshape(2, -1).T + [x, y]
        w = (grid - pts[0]) @ np.linalg.inv(pts[1:] - pts[0])
        w = np.c_[1 - w.sum(1), w]
        hit = w.min(1) >= -1e-6
        coord = w[hit] @ uv[tri]
        ix = np.clip((coord[:, 0] * width).astype(int), 0, width - 1)
        iy = np.clip(((1 - coord[:, 1]) * height).astype(int), 0, height - 1)
        opaque = atlas[iy, ix] >= 128
        for site, weights in zip(grid[hit][opaque], w[hit][opaque], strict=True):
            lookup[tuple(site)] = (tri, weights)
    return lookup


def _transport(track, samples, keys):
    tri, weights = (np.asarray(a) for a in zip(*(samples[k] for k in keys), strict=True))
    return sum(track[:, idx] * w[None, :, None] for idx, w in zip(tri.T, weights.T, strict=True))


def _angles(track, rest):
    before = rest - rest.mean(0)
    pos = track - track.mean(1, keepdims=True)
    cross = (before[:, 0] * pos[:, :, 1] - before[:, 1] * pos[:, :, 0]).sum(1)
    return np.rad2deg(np.unwrap(np.arctan2(cross, (before * pos).sum((1, 2)))))


def summarize(spec, data, textures):
    """Report the worst frame, not just the average of a nearly motionless mesh."""
    rows = {r["id"]: r for r in data["drawables"]}
    rest = {k: np.array(p).reshape(-1, 2) for k, p in zip(rows, data["rest"], strict=True)}
    tracks = {
        k: np.asarray(x).reshape(len(data["tracks"]), -1, 2)
        for k, x in zip(rows, zip(*data["tracks"], strict=True), strict=True)
    }
    if not all(np.isfinite(t).all() for t in [*rest.values(), *tracks.values()]):
        raise ValueError("导出模型出现无效坐标")
    issues = []
    result = {
        "frames": len(data["tracks"]),
        "groups": {},
        "seams": [],
        "issues": issues,
        "method": "Cubism, 60 Hz. Shared UV alpha >= 128. Peak relative slip of paired rest points in native pixels. Rotations are planar least-squares estimates.",
    }
    for name, group in spec["groups"].items():
        parts = {rows[k]["part"] for k in group}
        if (
            None in parts
            or len(parts) != 1
            or any(rows[k]["part"] != spec["parents"][k] for k in group)
        ):
            issues.append(f"{name} 未保留独立的原生组")
        info = {"parents": {k: rows[k]["part"] for k in group}}
        result["groups"][name] = info
        if name == "bust":
            info["excursion_px"] = {}
            for i, (k, v) in enumerate(rest.items()):
                if k not in group:
                    continue
                actual = []
                for axis in spec["axes"]:
                    d = np.asarray([f[i] for f in data["response"][axis]]).reshape(2, -1, 2) - v
                    actual.append(float(np.linalg.norm(d, axis=-1).max()))
                info["excursion_px"][k] = np.round(actual, 4).tolist()
                target = np.asarray(spec["excursion"].get(k, []))
                if (
                    target.shape != (len(actual),)
                    or not np.isfinite(actual).all()
                    or not np.allclose(actual, target, rtol=0.22, atol=0.35)
                ):
                    issues.append(f"{k} 原生位移偏离绑定画布，检查父变形器与网格坐标")
        else:
            angles = np.array([_angles(tracks[k], rest[k]) for k in group])
            info["sweep_deg"] = np.ptp(angles, axis=1).round(3).tolist()
            info["relative_sweep_deg"] = np.ptp(np.diff(angles, axis=0), axis=1).round(3).tolist()
    atlases = {}
    samples = {}
    for seam in spec["seams"]:
        a, b = seam["pair"]
        step = max(1, round(float(seam["width"]) / 32, 2))
        for k in (a, b):
            tex = rows[k]["tex"]
            if tex not in atlases:
                with Image.open(textures[tex]) as im:
                    atlases[tex] = np.array(im.convert("RGBA").getchannel("A"))
            if (k, step) not in samples:
                samples[k, step] = _opaque(rows[k], rest[k], atlases[tex], step)
        points = sorted(samples[a, step].keys() & samples[b, step].keys())
        record = {**seam, "sample_step_px": step, "support": len(points)}
        result["seams"].append(record)
        if not points:
            issues.append(f"{a} 与 {b} 未检测到共同覆盖")
            continue
        peak = np.zeros(len(data["tracks"]))
        for j in range(0, len(points), 512):
            p = points[j : j + 512]
            diff = _transport(tracks[a], samples[a, step], p) - _transport(
                tracks[b], samples[b, step], p
            )
            peak = np.maximum(peak, np.linalg.norm(diff, axis=-1).max(1))
        limit = max(1.0, 0.15 * seam["width"])
        record.update(
            peak_px=round(float(peak.max()), 4),
            worst_frame=int(peak.argmax()),
            p95_px=round(float(np.percentile(peak, 95)), 4),
            limit_px=round(float(limit), 4),
        )
        if peak.max() > limit:
            issues.append(f"{a} 与 {b} 共用接缝在第 {peak.argmax() + 1} 帧相差 {peak.max():.2f}px")
    return result
