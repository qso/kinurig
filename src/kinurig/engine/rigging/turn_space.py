"""Measure a painted face in its own eye-line coordinates.

Positions are native Cubism vertices (Y up). Width is a mesh extent, not
an estimate of visible iris pixels. Keep visibility as a separate check.
"""

from __future__ import annotations

import numpy as np

X, Y, LEAN = "ParamAngleX", "ParamAngleY", "ParamBodyLean"


def center(points):
    return (points.min(axis=-2) + points.max(axis=-2)) / 2


def dot(a, b):
    return np.sum(a * b, axis=-1)


def coordinates(poses):
    return np.array([[p.get(k, 0.0) for k in (X, Y, LEAN)] for p in poses])


class TurnSpace:
    """Use the same side's neutral paint and the same torso lean for each comparison."""

    def __init__(self, sample, ids):
        self.xy = sample["xy"]
        self.ids = ids
        self.poses = sample["poses"]
        self.x, self.y, self.lean = coordinates(self.poses).T
        lookup = {(x, y, b): i for i, (x, y, b) in enumerate(zip(self.x, self.y, self.lean))}
        self.rest = np.array([lookup[0, 0, b] for b in self.lean])
        self.level = np.array([lookup[x, 0, b] for x, b in zip(self.x, self.lean)])
        self.front = np.array([lookup[0, y, b] for y, b in zip(self.y, self.lean)])
        self.center = {k: center(v) for k, v in self.xy.items()}
        zero = lookup[0, 0, 0]
        self.eyes = sorted((ids["eyeL"], ids["eyeR"]), key=lambda key: self.center[key][zero, 0])
        left, right = (self.center[key] for key in self.eyes)
        self.mid = (right + left) / 2
        sep = right - left
        self.unit = np.linalg.norm(sep[self.rest], axis=1)
        if self.unit.min() < 2:
            raise ValueError("两眼中心过近，无法建立转头坐标")
        self.along = sep[self.rest] / self.unit[:, None]
        self.up = self.along[:, ::-1] * [-1, 1]
        self.sign = np.where(self.x < 0, -1.0, 1.0)
        self.gap = dot(sep, self.along) / self.unit
        self.rise = dot(sep, self.up) / self.unit
        self.tilt = np.degrees(np.arctan2(self.rise, self.gap))
        self.travel = self.sign * dot(self.mid - self.mid[self.rest], self.along) / self.unit
        left, right = (self.width(key) for key in self.eyes)
        self.near = np.where(self.x < 0, right, left)
        self.far = np.where(self.x < 0, left, right)
        self.nose = self.offset(ids["nose"]) if "nose" in ids else None
        self.mouth = self.offset(ids["lips"]) if "lips" in ids else None

    def width(self, key):
        extent = np.ptp(dot(self.xy[key], self.along[:, None, :]), axis=1)
        if extent[self.rest].min() < 0.25:
            raise ValueError(f"无法测量 {key} 的中性宽度")
        return extent / extent[self.rest]

    def offset(self, key):
        delta = self.center[key] - self.mid
        return self.sign * dot(delta - delta[self.rest], self.along) / self.unit

    def cheek_room(self):
        """Far canthus to the face envelope, in neutral eye separations.

        Intersect the projected hull at eye height, so a wide forehead
        cannot supply space at a narrow cheek. This is a conservative
        travel budget only. Painted visibility is checked after export.
        """
        from scipy.spatial import ConvexHull, QhullError

        face = self.xy.get(self.ids.get("face"))
        room = np.zeros_like(self.unit)
        if face is None:
            return room
        for i, direction in enumerate(self.sign):
            eye = self.eyes[int(direction > 0)]
            normal = direction * self.along[i]
            points = face[i] - self.center[eye][i]
            try:
                ring = points[ConvexHull(points).vertices]
            except QhullError:
                continue
            u, v = ring @ normal, ring @ self.up[i]
            du, dv = np.roll(u, -1) - u, np.roll(v, -1) - v
            cross = (v > 0) != (np.roll(v, -1) > 0)
            if cross.any():
                edge = np.max(u[cross] - v[cross] * du[cross] / dv[cross])
                corner = np.max((self.xy[eye][i] - self.center[eye][i]) @ normal)
                room[i] = (edge - corner) / self.unit[i]
        return room

    def snapshot(self, yaw=30, pitch=25):
        """Uniform profile and compound poses, independent of the fitted control grid."""
        data = {}
        values = {
            "far_width": self.far,
            "near_width": self.near,
            "spacing": self.gap,
            "eye_line_deg": self.tilt,
            "eye_travel": self.travel,
        }
        if self.nose is not None:
            values["nose_offset"] = self.nose
        if self.mouth is not None:
            values["lip_offset"] = self.mouth
        for i, (x, y, b) in enumerate(zip(self.x, self.y, self.lean)):
            if b == 0 and abs(x) == yaw and abs(y) in (0, pitch):
                data[f"{x:g},{y:g}"] = {k: round(float(v[i]), 5) for k, v in values.items()}
        return data


def correction(space: TurnSpace, brows, gain):
    """Return screen-space deltas. Only supply the missing part of a turn.

    The envelope is a smooth approximation to native measurements of our
    reference set. It saturates past the performance range. Preserve existing
    pitch, rest asymmetry, roll, and the original jaw/ear/neck relationship.
    """
    if space.nose is None or space.mouth is None:
        raise ValueError("缺少独立鼻唇时只测量可见绘面，保留原头部绑定")
    level = space.level
    # Diminishing response toward the extended yaw keys. Never extrapolate.
    arc = np.sin(np.minimum(abs(space.x) * np.pi / 100, np.pi / 2))
    narrow = np.clip(space.gap[level] - (1 - 0.29 * arc), 0, 0.143 * arc)
    # Spend only the room available at *all* pitch keys of the same turn.
    # A separate budget per pitch makes the face slide sideways when nodding.
    budget = np.full_like(arc, np.inf)
    np.minimum.at(budget, level, space.cheek_room())
    limit = np.maximum(0, budget[level] - 0.105) * 0.73 + 0.5 * narrow
    advance = np.minimum(
        limit, np.clip(0.49 * arc - space.travel[level], 0.42 * narrow, 0.166 * arc)
    )
    # Remove the separate yaw and nod contributions. Correct only their interaction.
    coupled = space.rise - space.rise[level] - space.rise[space.front]
    desired = -space.sign * arc * np.where(space.y > 0, 0.079, 0.106) * space.y / 25
    slope = np.sign(desired) * np.clip(abs(desired) - np.sign(desired) * coupled, 0, abs(desired))
    result = {}

    def add(key, dx, dy, dw):
        move = (
            space.along * np.asarray(dx)[:, None]
            + space.up * np.broadcast_to(dy, space.x.shape)[:, None]
        )
        result[key] = gain * np.column_stack((move * space.unit[:, None], dw))

    for sign, eye in zip((-1, 1), space.eyes, strict=True):
        w = space.width(eye)[level]
        dw = np.where(
            sign == space.sign,
            np.clip((1 - 0.54 * arc) / w - 1, -0.23, 0),
            np.clip((1 + 0.11 * arc) / w - 1, 0, 0.085),
        )
        dx = space.sign * advance - 0.5 * sign * narrow
        dy = sign * 0.5 * slope
        add(eye, dx, dy, dw)
        add(brows[eye], dx, dy, 0.67 * dw)
    # The midline follows the orbits. Residual parallax is small when the
    # solver has already projected the nose, which is common on dense rigs.
    nose = np.clip(0.195 * arc - space.nose[level], -0.022 * arc, 0.009 * arc)
    lip = np.clip(0.05 * arc - space.mouth[level], -0.013 * arc, 0.007 * arc)
    width = space.width(space.ids["lips"])[level]
    add(space.ids["nose"], space.sign * (advance + nose), 0, np.zeros_like(arc))
    add(
        space.ids["lips"],
        space.sign * (advance + lip),
        0,
        np.clip((1 - 0.165 * arc) / width - 1, -0.065, 0),
    )
    return result
