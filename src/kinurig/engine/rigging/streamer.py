"""A hanging strip carries an inextensible moving centre curve in its own ArtMesh.

Fit the painted centreline in canvas units, including the part behind the skirt.
A rotating cross-section transports the paint instead of stretching the terminal
row. The three parameters sample different joints of the same native pendulum.
"""

from __future__ import annotations

import hashlib
import itertools

import numpy as np

from .flow_mesh import apply, topology
from .follow_through import _chain, _driver
from .material_motion import _inputs, _links


def spine(vertices, triangles, guide):
    """Insert evenly spaced medial points inside the existing ink contour."""
    low = vertices.min(0)
    box = np.ptp(vertices, axis=0)
    size = np.array(guide["size"])
    v = (vertices - low) / box * size
    step = guide.get("spacing_px") or np.clip(guide["arc_px"] / 21, 8, 42)
    line = np.array(guide["centre_x"])
    xy = np.c_[line, np.linspace(0, 1, len(line))] * size
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    # Use the actual outline at each section. The paint and compiled
    # contour have slightly different padding and normalized origins.
    segments = v[triangles]
    anchors = []
    for distance in np.arange(0.67 * step, arc[-1] - 0.55 * step, step):
        y = np.interp(distance, arc, xy[:, 1])
        a, b = segments, np.roll(segments, -1, axis=1)
        hit = (a[:, :, 1] <= y) != (b[:, :, 1] <= y)
        p, q = a[hit], b[hit]
        if not len(p):
            continue
        cross = (p[:, 0] + (y - p[:, 1]) * (q[:, 0] - p[:, 0]) / (q[:, 1] - p[:, 1])).reshape(-1, 2)
        limits = np.sort(cross, axis=1)
        x = np.interp(distance, arc, xy[:, 0])
        target = 0.6 * x + 0.4 * np.mean([limits.min(), limits.max()])
        if not ((limits[:, 0] <= target) & (limits[:, 1] >= target)).any():
            continue
        pos = np.array([target, y])
        if np.min(np.linalg.norm(v - pos, axis=1)) > min(step * 0.24, guide["width_px"] * 0.16):
            anchors.append(pos / size * box + low)
    return np.array(anchors).reshape(-1, 2)


def _smooth(x):
    f = np.clip(x, 0, 1)
    return f * f * (3 - 2 * f)


def bend(vertices, guide, values):
    """Integrate rotated *segments* and carry transverse offsets with their tangent."""
    size = np.asarray(guide["size"])
    if "carrier" in guide:
        carrier = guide["carrier"]
        full = np.asarray(carrier["size"])
        origin = np.asarray(guide["offset"])
        # Every triangle on both sides of a join follows the same field.
        common = (vertices * size + origin) / full
        return (bend(common, carrier, values) * full - origin) / size
    yy = np.linspace(0, 1, 241)
    xx = np.interp(yy, np.linspace(0, 1, len(guide["centre_x"])), guide["centre_x"])
    track = np.column_stack([xx, yy]) * size
    steps = np.diff(track, axis=0)
    arc = np.r_[0, np.cumsum(np.linalg.norm(steps, axis=1))]
    depth = arc / arc[-1]
    start = min(0.71, guide["exit"] or 0)
    # A tied knot pivots. Keep its attachment, then pass the turn to the
    # middle and free end. The free end follows after the knot reverses.
    opening = _smooth(depth / 0.045)
    middle = _smooth((depth - 0.24) / 0.31)
    tip = _smooth((depth - max(0.51, start - 0.08)) / 0.35)
    degrees = opening * (
        (1 - middle) * 12 * values[0] + middle * ((1 - tip) * 11 * values[1] + tip * 12 * values[2])
    )
    a = np.radians(degrees)
    mid = (a[:-1] + a[1:]) / 2

    def rotate(xy, angle):
        c, s = np.cos(angle), np.sin(angle)
        x, y = xy.T
        return np.column_stack([c * x + s * y, c * y - s * x])

    curve = np.vstack([track[0], track[0] + np.cumsum(rotate(steps, mid), axis=0)])
    y = vertices[:, 1]
    pivot = np.column_stack([np.interp(y, yy, p) for p in track.T])
    target = np.column_stack([np.interp(y, yy, p) for p in curve.T])
    return (target + rotate(vertices * size - pivot, np.interp(y, yy, a))) / size


def _ratio(v, triangles):
    a, b, c = v[triangles].transpose(1, 0, 2)
    p, q = b - a, c - a
    return p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]


def _respect_thin_edges(v, tri, size, data):
    """Keep the altitude of thin ears when a curved row crosses a long edge.

    For an almost collinear triangle, the displacement of the middle sample
    must agree with both ends of the much longer diagonal. Interpolate in
    its moving local frame, including the perpendicular component. This
    constraint is linear in the keyed positions, so it survives interpolation.
    Never relax a whole ribbon because of a fraction of a pixel on its rim.
    """
    size = np.asarray(size)
    ref = v * size
    keys = tuple(data)
    frames = np.array([data[k] * size for k in keys])
    area = _ratio(ref, tri)
    active = abs(area) > 1e-8
    for _pass in range(4):
        ratios = np.array([_ratio(q, tri) for q in frames]) / np.where(active, area, 1)
        worst = ratios.min(0)
        bad = np.flatnonzero(active & (worst < 0.48))
        if not len(bad):
            break
        for idx in bad[np.argsort(worst[bad])]:
            ids = tri[idx]
            sides = ref[np.roll(ids, -1)] - ref[ids]
            length2 = np.sum(sides**2, axis=1)
            i = np.argmax(length2)
            if abs(area[idx]) > 0.13 * length2[i]:
                continue
            a, b, c = np.roll(ids, -i)
            axis = sides[i]
            u = np.dot(ref[c] - ref[a], axis) / length2[i]
            w = area[idx] / length2[i]
            delta = frames[:, b] - frames[:, a]
            target = frames[:, a] + u * delta + w * delta[:, ::-1] * [-1, 1]
            # Large corrections indicate a bad cut, rather than a thin ear.
            if np.linalg.norm(target - frames[:, c], axis=1).max() <= min(size) * 0.035:
                frames[:, c] = target
    return {key: frame / size for key, frame in zip(keys, frames, strict=True)}


def forms(v, tri, guide, max_gain=1.0):
    """Protect narrow triangles at all combined extrema, including the fork."""
    v = (v - v.min(0)) / np.ptp(v, axis=0)
    neutral = _ratio(v, tri)
    active = np.abs(neutral) > 1e-10
    if not active.any():
        raise ValueError("飘带没有有效三角形")
    if len(v) > 256:
        raise ValueError("飘带的连续网格超过单次写入容量，请先分离不同挂点")
    positions = list(itertools.product((-1, 0, 1), repeat=3))
    for gain in (1.0, 0.85, 0.7, 0.55, 0.4, 0.28):
        if gain > max_gain:
            continue
        data = {key: bend(v, guide, np.array(key) * gain) for key in positions}
        data = _respect_thin_edges(v, tri, guide["size"], data)
        minimum = min(np.min(_ratio(q, tri)[active] / neutral[active]) for q in data.values())
        if minimum > 0.32:
            break
    else:
        raise ValueError("飘带组合关键形会翻面，需复核轮廓和接缝")
    mapping = {}
    for key, end in data.items():
        if key == (0, 0, 0):
            continue
        ops = []
        for first in range(0, len(v), 16):
            ids = list(range(first, min(len(v), first + 16)))
            ops.append(
                {
                    "type": "landmarks",
                    "selection": {"indices": ids},
                    "from": v[ids].tolist(),
                    "to": end[ids].tolist(),
                }
            )
        mapping[key] = ops
    return mapping, gain, float(minimum)


async def bind_strips(session, guides, parts, params):
    """Write an ordinary 3 × 3 × 3 key grid and sample one five-link chain."""
    if not guides:
        return {}
    meshes = {c["layer"]: c["mesh"] for c in parts}
    from .rest_space import sample_rest

    # Measure once, before adding the medial vertices. Their insertion
    # lies within the outline and hence does not change its bounds.
    rest = await sample_rest(session, [meshes[k] for k, v in guides.items() if "carrier" in v])
    guides = dict(guides)
    for key, g in list(guides.items()):
        if "carrier" not in g:
            continue
        points = rest[meshes[key]]
        size = np.ptp(points, axis=0)
        offset = points.min(0) - g["origin"]
        full = g["carrier"]
        t = np.linspace(0.0, 1.0, len(full["centre_x"]))
        centre_x = (
            np.interp((t * size[1] + offset[1]) / full["size"][1], t, full["centre_x"])
            * full["size"][0]
            - offset[0]
        ) / size[0]
        guides[key] = dict(
            g,
            size=size.tolist(),
            offset=offset.tolist(),
            centre_x=centre_x.round(6).tolist(),
            frame="compiled",
        )
    result = {}
    groups = {}
    for key, guide in guides.items():
        groups.setdefault(guide.get("strand", key), []).append(key)
    for carrier, keys in groups.items():
        keys.sort(key=lambda k: guides[k].get("section", 0))
        guide = guides[keys[0]].get("carrier", guides[keys[0]])
        code = hashlib.sha256(carrier.encode()).hexdigest()[:10]
        axes = ["ParamTape" + name + code for name in ("Root", "Fold", "End")]
        fields = []
        gain = 1.0
        for key in keys:
            mesh = meshes[key]
            target = "mesh:" + mesh
            v, t, e = await topology(session, mesh)
            n = len(v)
            points = spine(v, t, guides[key])
            if len(points):
                edits = [
                    {
                        "operation": "canvas_topology",
                        "request": dict(
                            id=mesh,
                            action="add_points",
                            anchors=[{"x": float(x), "y": float(y)} for x, y in points],
                        ),
                    },
                    {
                        "operation": "canvas_topology",
                        "request": dict(id=mesh, action="retriangulate"),
                    },
                ]
                await apply(session, edits, "按飘带弧长补中线")
                v, t, e = await topology(session, mesh)
            item = (await session.call("workspace_inspect", {"target": target}))[0]
            if item.get("target") != target:
                raise ValueError(f"未能读取飘带网格 {target}")
            if item.get("axes"):
                raise ValueError(f"飘带 {key} 已存在网格轴，请保留其原始形变")
            try:
                _, gain, _ = forms(v, t, guides[key], gain)
            except ValueError as exc:
                raise ValueError(f"{key} {exc}") from exc
            fields.append((key, v, t, e, n))

        def op(action, **kw):
            return {"operation": action, "request": kw}

        req = [
            op(
                "parameter_create",
                parameter_id=axis,
                name="飘带 · " + label + " " + carrier,
                min=-1,
                max=1,
                default=0,
            )
            for axis, label in zip(axes, ("起摆", "中弯", "末梢"), strict=True)
        ]
        for key, v, t, e, n in fields:
            mesh = meshes[key]
            target = "mesh:" + mesh
            changes, _, minimum = forms(v, t, guides[key], gain)
            req.append(
                op(
                    "keyform_apply",
                    changes=[{"op": "seed", "target": target, "key": dict.fromkeys(axes, 0)}],
                )
            )
            req.append(
                op(
                    "rig_deform",
                    changes=[
                        {
                            "target": target,
                            "key": dict(zip(axes, values, strict=True)),
                            "operations": ops,
                        }
                        for values, ops in changes.items()
                    ],
                )
            )
            result[mesh] = dict(
                layer=key,
                axes=axes,
                guide=guides[key],
                boundary=len(np.unique(e)),
                interior=len(np.unique(t)) - len(np.unique(e)),
                spine=len(v) - n,
                triangles=len(t),
                gain=gain,
                min_authored_area_ratio=minimum,
                sampled_joints=[2, 3, 4],
                keys=27,
                strand=carrier,
                members=[meshes[k] for k in keys],
            )
        await apply(session, req, "飘带逐段弯曲与转向")
        side = 1 if guide["tip_x"] > guide["root_x"] else -1
        inputs = _inputs(
            [
                ("ParamAngleX", "x", 35),
                ("ParamBodyAngleX", "x", 17),
                ("ParamAngleZ", "angle", 17),
                ("ParamBodyAngleZ", "angle", 7),
                ("ParamAngleY", "x", 9 * side),
                ("ParamBodyAngleY", "x", 13 * side),
                ("ParamSkelCrouch", "x", -2 * side),
            ],
            params,
        )
        if inputs:
            ratio = guide["arc_px"] / guide["width_px"]
            radius = float(np.clip(4.55 + ratio * 0.027, 4.7, 5.65))
            articulated = "ParamSkelCrouch" in params
            lengths = [round(radius * x, 4) for x in (1.08, 1.04, 1, 0.93, 0.81)]
            # Segmenting the drawing adds no physical joints. Sample the same
            # short chain on both sides of every join. Damp the tip so fast
            # turns die away without flattening the bend halfway down the strip.
            if articulated:
                chain = _links(lengths, 0.71, 0.87, 0.79)
                for i, seg in enumerate(chain):
                    seg["mobility"] = 0.71 - 0.0125 * i
            else:
                chain = _links(lengths, 0.76, 0.82, 0.70)
                for i, seg in enumerate(chain):
                    seg["mobility"] = 0.76 + 0.009 * i
            # The coordinated standing rig sends smaller torso excursions
            # through the tracker. Keep the head particle clear of saturation
            # while carrying the remaining angle into the bend and free end.
            scales = (-2.68, -2.94, -2.70) if articulated else (-2.22, -2.24, -1.85)
            await _chain(
                session,
                meshes[keys[0]],
                "Tape" + code,
                "飘带 · 逐段跟随 " + carrier,
                inputs,
                chain,
                [_driver(axis, i, s) for axis, i, s in zip(axes, (2, 3, 4), scales, strict=True)],
                16,
            )
    return result
