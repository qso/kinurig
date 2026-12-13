"""Staging for editable, one-shot Live2D performances.

Direct gaze, the head, the rib cage and the pelvis have different beats.
Let the simulated layers respond to those beats: never animate physics output
channels in the motion itself. Every cue returns to the rig's own neutral.
"""

from __future__ import annotations

import math
from itertools import pairwise

from .acting_face import focus_values
from .profiles import profile_settings
from .stance_projection import bend_parameters


def _keys(samples):
    """Monotone cubic Hermite interpolation with still endpoints.

    The editor stores Bezier handle *time fractions* and absolute value deltas.
    Zero the tangent at a reversal. Limit the two sides independently so a
    short glance followed by a long hold cannot overshoot the rig's range.
    """
    delta = [(y - x, b - a) for (a, x), (b, y) in pairwise(samples)]
    keys = []
    for i, (time, value) in enumerate(samples):
        tangent = 0.0
        if 0 < i < len(delta):
            v0, h0 = delta[i - 1]
            v1, h1 = delta[i]
            if v0 * v1 > 0:
                w0, w1 = h0 + 2 * h1, h1 + 2 * h0
                tangent = (w0 + w1) / (w0 * h0 / v0 + w1 * h1 / v1)
        key = {"time": time, "value": value, "interpolation": "BEZIER"}
        for name, index, sign in (("in", i - 1, -1), ("out", i, 1)):
            if 0 <= index < len(delta):
                span, duration = delta[index]
                length = min(abs(span) * 0.5, abs(tangent) * duration / 3)
                key[name] = [1 / 3, sign * math.copysign(length, tangent)]
        keys.append(key)
    return keys


class Performance:
    """Beat times in seconds. Cues can use native angle, lip or joint units."""

    def __init__(self, name, duration, params, profile):
        self.name = name
        self.duration = duration
        self.params = params
        self.tracks = {}
        self.gain = {"calm": 0.68, "lively": 0.88, "dancer": 1.0}[profile]
        guide = profile_settings(profile)
        self.limits = {
            "Param" + part + axis: limit
            for part, limits in (("Angle", guide.head), ("BodyAngle", guide.body))
            for axis, limit in zip("XYZ", limits, strict=True)
        }

    def cue(self, channel, beats, *, gain=1.0, offset=0.0):
        key = "Param" + channel
        if key not in self.params:
            return
        p = self.params[key]
        neutral = p.get("default", 0.0)
        lo, hi = p["min"], p["max"]
        if key in self.limits:
            gain *= self.gain
            lo, hi = max(lo, -self.limits[key]), min(hi, self.limits[key])
        samples = [(round(t + offset, 5), neutral + (v - neutral) * gain) for t, v in beats]
        if not samples or hi <= lo:
            return
        # Scale each sign once across the track. Per-key clipping creates
        # flat spots near a reversal on rigs with short parameter ranges.
        above = max(0, max(v - neutral for _, v in samples))
        below = max(0, max(neutral - v for _, v in samples))
        pos = min(1, (hi - neutral) / above) if above else 1.0
        neg = min(1, (neutral - lo) / below) if below else 1.0
        samples = [
            (t, max(lo, min(hi, neutral + (v - neutral) * (pos if v > neutral else neg))))
            for t, v in samples
        ]
        if all(abs(v - neutral) < 1e-6 for _, v in samples):
            return
        samples = [(0.0, neutral), *samples, (self.duration, neutral)]
        if any(a >= b for (a, _), (b, _) in pairwise(samples)):
            raise ValueError(f"表演节拍不连续 {self.name} / {key}")
        if key in self.tracks:
            raise ValueError(f"同一动作重复驱动 {key}")
        self.tracks[key] = _keys(samples)

    def pose(self, part, beats, offsets):
        for i, axis in enumerate("XYZ", 1):
            self.cue(part + "Angle" + axis, [(b[0], b[i]) for b in beats], offset=offsets[i - 1])

    def head(self, *beats):
        self.pose("", beats, (0, 0.028, 0.071))

    def torso(self, *beats):
        self.pose("Body", beats, (0, 0.04, 0.065))

    def gaze(self, *beats):
        for i, axis in enumerate("XY", 1):
            self.cue("EyeBall" + axis, [(b[0], b[i]) for b in beats])

    def blink(self, *times):
        for side, delay in (("L", 0), ("R", 0.009)):
            self.cue(
                "Eye" + side + "Open",
                [
                    (t + dt, v)
                    for t in times
                    for dt, v in [(0, 1), (0.071, 0.022), (0.101, 0), (0.211, 1.012), (0.27, 1)]
                ],
                offset=delay,
            )

    def brow(self, *beats, bias=0.0):
        for side, scale in (("L", 1 - bias), ("R", 1 + bias)):
            self.cue("Brow" + side + "Y", beats, gain=scale)

    def arms(self, *beats):
        """A low free arm responds a little later than its shoulder."""
        for i, side in enumerate("LR", 1):
            primary = [(b[0], b[i]) for b in beats]
            for key, scale, lag in (
                ("Arm" + side + "A", 1.0, 0),
                ("Arm" + side + "B", 0.63, 0.083),
                ("Hand" + side, 0.43, 0.166),
            ):
                self.cue(key, primary, gain=self.gain * scale, offset=lag)

    def build(self, key):
        return {
            "id": key,
            "name": self.name,
            "duration": self.duration,
            "fps": 60,
            "loop": False,
            "fade_in": 0.145,
            "fade_out": 0.23,
            "curves": [{"parameter": p, "keys": ks} for p, ks in self.tracks.items()],
        }


def _wave_reach(params, features):
    """Find the upward diagonal from the measured, relaxed wrist-to-elbow ray.

    The wrist sweeps independently twice. Keep flexion short when the model
    has no separate forearm, and respect the support of the FK key grid.
    """
    arms = features.get("skeleton", {}).get("registered_arm_anchors", {})
    from .arm_fit import gesture_side

    side = gesture_side(features.get("skeleton", {}), params)[0].upper()
    arm = arms.get("right" if side == "R" else "left", {})
    anchors = arm.get("anchors_px", [])
    rest = 22.0
    if len(anchors) >= 3:
        (_, _), (x0, y0), (x1, y1) = anchors[:3]
        rest = math.degrees(math.atan2(abs(x1 - x0), max(0.01, y1 - y0)))
    joint = "ParamArm" + side
    live = features.get("material_motion", {}).get("follow_through", {}).get("arm_outputs", [])
    # The SDK mixes each physical output with the FK track once. Solve
    # the neutral share in reverse instead of raising the upper arm.
    mix = {o["parameter"]: max(0.65, 1 - o.get("weight", 0) / 100) for o in live}

    def reach(key, target, limit):
        p = params.get(key, {})
        return max(0.0, min(p.get("max", 0.0), limit, target / mix.get(key, 1.0)))

    shoulder = reach(joint + "A", max(20.0, min(27.0, 31.0 - 0.24 * rest)), 31.0)
    # With FK the exterior angle of the forearm is the sum of the
    # resting diagonal, abduction and flexion. Leave the wrist free.
    supported = len(anchors) >= 3
    measured = features.get("acting", {}).get("elbows", {}).get(joint + "B", {})
    limit = measured.get("max", 60.0 if supported else 48.0)
    target = 151.0 - rest - shoulder * mix.get(joint + "A", 1.0)
    elbow = reach(joint + "B", max(62.0, target) if supported else 48.0, limit)
    wrist = reach("ParamHand" + side, 26.0, 38.0)
    return side, shoulder, elbow, wrist


def _wave(p, features):
    side, a, b, w = _wave_reach(p.params, features)
    other = "L" if side == "R" else "R"
    sign = 1 if side == "R" else -1
    p.gaze(
        (0.07, 0, 0.04),
        (0.21, -0.27 * sign, 0.11),
        (0.53, -0.16 * sign, 0.085),
        (0.76, 0.1 * sign, 0.045),
        (1.9, 0.058 * sign, 0.035),
        (2.21, -0.08 * sign, -0.04),
        (2.66, 0, 0.015),
    )
    p.head(
        (0.16, -2 * sign, -1, 1.5 * sign),
        (0.58, -9 * sign, 5, 5.4 * sign),
        (0.99, 3 * sign, 3, -7.9 * sign),
        (1.47, 5 * sign, 4, -5.8 * sign),
        (1.89, 3 * sign, 2.4, -7.3 * sign),
        (2.37, -2.8 * sign, -3, 2.2 * sign),
        (2.79, 1.1 * sign, 1, -0.9 * sign),
    )
    p.torso(
        (0.24, 1 * sign, -0.92, 0.45 * sign),
        (0.74, -4.5 * sign, 2.3, -1.8 * sign),
        (1.24, -2.2 * sign, 1.1, -3.6 * sign),
        (1.88, -3.2 * sign, 1.7, -2.9 * sign),
        (2.48, 1.1 * sign, -1.0, 1 * sign),
        (2.93, -0.16 * sign, 0.15, -0.11 * sign),
    )
    p.cue(
        "SkelWeight",
        [
            (0.24, -0.042 * sign),
            (0.87, 0.148 * sign),
            (1.75, 0.12 * sign),
            (2.55, -0.046 * sign),
            (2.96, 0.006 * sign),
        ],
    )
    p.cue(
        "Arm" + side + "A",
        [
            (0.16, -2),
            (0.42, 0.5 * a),
            (0.78, a),
            (1.14, 0.93 * a),
            (1.64, 0.98 * a),
            (1.96, 0.9 * a),
            (2.35, 0.31 * a),
            (2.63, -1.7),
            (2.98, 0.43),
        ],
        gain=0.82 + 0.18 * p.gain,
    )
    p.cue(
        "Arm" + side + "B",
        [
            (0.13, -1.6),
            (0.45, 0.49 * b),
            (0.76, 0.93 * b),
            (0.96, b),
            (1.22, 0.91 * b),
            (1.51, 0.997 * b),
            (1.78, 0.908 * b),
            (2.0, 0.97 * b),
            (2.36, 0.64 * b),
            (2.73, -1.5),
            (3.0, 0.45),
        ],
        gain=0.86 + 0.14 * p.gain,
    )
    p.cue(
        "Hand" + side,
        [
            (0.25, -6.1),
            (0.55, -2.8),
            (0.78, 0.65 * w),
            (0.99, w),
            (1.28, -0.43 * w),
            (1.57, w),
            (1.84, -0.31 * w),
            (2.11, 0.68 * w),
            (2.4, -0.28 * w),
            (2.76, 0.12 * w),
            (3.0, -0.02 * w),
        ],
    )
    p.cue("Arm" + other + "A", [(0.23, 1), (0.81, -4.2), (1.76, -2.9), (2.39, 3.1), (2.82, -0.39)])
    p.cue("Arm" + other + "B", [(0.31, 0.68), (0.96, 2.3), (1.87, 1.3), (2.59, -1.9), (2.91, 0.34)])
    p.cue("MouthForm", [(0.13, 0.04), (0.56, 0.78), (1.14, 0.94), (1.92, 0.86), (2.61, 0.32)])
    p.cue("MouthOpenY", [(0.35, 0), (0.57, 0.37), (0.82, 0.15), (0.99, 0.29), (1.38, 0)])
    p.brow((0.24, 0.08), (0.56, 0.32), (1.51, 0.19), (2.38, 0.045), bias=0.21)
    p.blink(0.32, 2.22)


def _shy(p):
    p.gaze(
        (0.09, 0, 0.02),
        (0.22, 0.44, -0.13),
        (0.5, 0.31, -0.2),
        (0.71, -0.21, -0.44),
        (1.27, -0.16, -0.36),
        (1.88, 0.29, 0.26),
        (2.28, -0.08, 0.19),
        (2.88, 0, 0.05),
    )
    p.head(
        (0.28, 5, 2, 1),
        (0.57, 9, 1, -2),
        (1.12, -12, -14, -8.8),
        (1.57, -10, -11.7, -7.4),
        (2.17, -5, -6, -10.5),
        (2.69, 3, 2.2, 1.1),
        (3.11, -0.62, -0.55, -0.47),
    )
    p.torso(
        (0.42, 2, 1, 1.1),
        (1.23, -4, -3.3, -3.6),
        (1.82, -3, -1.8, -2.68),
        (2.22, -2.6, -2, -3.8),
        (2.86, 0.63, 0.46, 0.45),
    )
    p.cue("SkelWeight", [(0.48, -0.068), (1.32, 0.147), (2.1, 0.106), (2.94, -0.034)])
    p.arms(
        (0.48, 0.75, 0.32),
        (1.22, -4.6, -3.2),
        (1.95, -3.5, -2.9),
        (2.65, 1.76, 1.23),
        (3.07, -0.29, -0.28),
    )
    p.cue("ExprBlush", [(0.22, 0), (0.86, 0.64), (1.44, 0.81), (2.29, 0.71), (3.09, 0.08)])
    p.cue("ForeheadKnit", [(0.42, -0.12), (1.15, -0.49), (2.16, -0.32), (2.89, -0.08)])
    p.cue(
        "MouthForm",
        [(0.29, 0.17), (0.55, 0.39), (0.96, 0.02), (1.61, 0.23), (2.19, 0.62), (2.88, 0.24)],
    )
    p.cue("MouthPuckerWiden", [(0.42, 0.02), (1.13, -0.37), (2.25, -0.13)])
    p.blink(0.59, 2.44)


def _tilt(p):
    p.gaze(
        (0.09, -0.06, 0),
        (0.21, 0.48, 0.13),
        (0.54, 0.28, 0.15),
        (1.27, 0.14, 0.05),
        (1.49, -0.17, 0.056),
        (2.14, 0, 0),
    )
    p.head(
        (0.19, -2, 1, -2),
        (0.62, 13, 5.2, 11.5),
        (0.89, 11, 3.2, 9.1),
        (1.43, 8.6, 1, 13.5),
        (1.87, 5, 2, 10),
        (2.31, -2.2, -1.6, -2.1),
        (2.61, 0.37, 0.17, 0.41),
    )
    p.torso(
        (0.24, -0.74, 0.25, -0.71),
        (0.87, 4.0, 1.9, 2.65),
        (1.61, 2.9, 0.21, 3.5),
        (2.44, -0.64, -0.48, -0.59),
    )
    p.cue("SkelWeight", [(0.37, 0.046), (0.98, -0.097), (1.76, -0.076), (2.55, 0.019)])
    p.arms((0.37, -1, 1.1), (0.93, 3.4, -2.4), (1.61, 1.6, -2.4), (2.33, -1.75, 1.1))
    p.brow((0.17, -0.028), (0.59, 0.36), (1.07, 0.18), (1.45, 0.34), (2.25, -0.04), bias=0.46)
    p.cue("MouthForm", [(0.46, -0.15), (0.88, 0.06), (1.47, 0.31), (2.34, 0.14)])
    p.cue("MouthOpenY", [(0.26, 0), (0.54, 0.185), (0.82, 0.122), (1.19, 0)])
    p.blink(1.93)


def _huff(p):
    """A glance, held frown, turn away and a restrained look back."""
    p.gaze(
        (0.1, 0.02, 0),
        (0.23, 0.37, -0.09),
        (0.46, 0.14, 0.05),
        (0.81, -0.18, 0.1),
        (1.16, -0.56, -0.095),
        (1.71, -0.32, -0.15),
        (2.03, 0.36, 0.04),
        (2.67, 0.14, 0.055),
        (3.32, 0.02, 0.03),
    )
    p.head(
        (0.18, 2.6, 2.9, 2),
        (0.53, 6.0, -7.4, -5.7),
        (0.86, 2, -3, -2),
        (1.32, -20, 6.8, 9.2),
        (1.64, -17.0, 3.5, 6.9),
        (2.18, -14.0, -2.2, 5.4),
        (2.54, -11.9, -4.2, 4.6),
        (3.08, 2.15, 1.93, -1.6),
        (3.46, -0.39, -0.63, 0.25),
    )
    p.torso(
        (0.24, 1.0, 1.0, 0.74),
        (0.61, 2.63, -2.7, -1.93),
        (0.93, 1.0, -0.43, -1.1),
        (1.49, -6.13, 2.6, 3.75),
        (1.92, -4.86, 1.3, 2.65),
        (2.58, -3.94, -1.2, 2.1),
        (3.25, 0.81, 0.51, -0.62),
    )
    p.cue(
        "SkelWeight", [(0.28, 0.011), (0.68, -0.075), (1.54, 0.151), (2.32, 0.127), (3.36, -0.02)]
    )
    p.arms(
        (0.29, -0.53, -0.22),
        (0.67, 3.9, 3.66),
        (1.54, -4.0, 6.3),
        (1.93, -2.6, 3.9),
        (2.76, -1.78, 2.06),
        (3.21, 1.82, -2.1),
    )
    for key, (v, mode) in focus_values(p.params).items():
        if mode == "MULTIPLY":
            continue
        p.cue(
            key[5:],
            [
                (0.14, 0),
                (0.5, 0.91 * v),
                (0.81, 0.82 * v),
                (1.29, v),
                (2.2, 0.88 * v),
                (2.77, 0.57 * v),
                (3.37, 0),
            ],
        )
    p.blink(0.93, 2.78)


def _sway(p):
    # The two sides have unequal accents. Cross centre without coming to a stop.
    p.gaze(
        (0.1, 0.04, 0),
        (0.31, 0.37, 0.082),
        (0.91, 0.12, 0.064),
        (1.68, 0.08, -0.041),
        (1.91, -0.41, 0.035),
        (2.62, -0.16, 0.062),
        (3.31, -0.12, -0.057),
        (3.64, 0.12, 0.022),
        (4.21, 0, 0),
    )
    p.head(
        (0.23, -1.88, -1.37, -1.7),
        (0.84, 12.6, 4.2, 6.2),
        (1.29, 9.3, 2.5, 3.6),
        (1.77, 7, -2.41, 2.6),
        (2.51, -15.1, 3.7, -8.21),
        (2.93, -12, 1.9, -6),
        (3.51, -8, -2, -3.6),
        (4.09, 2.5, 1.2, 1.9),
        (4.49, -0.56, -0.33, -0.34),
    )
    p.torso(
        (0.31, -1.11, -0.74, 0.31),
        (1.06, 4.85, 1.7, -3.21),
        (1.73, 3.63, -1.37, -2.24),
        (2.73, -5.1, 2.1, 3.79),
        (3.41, -3.62, -1.0, 2.14),
        (4.21, 0.87, 0.43, -0.64),
        (4.56, -0.13, -0.11, 0.21),
    )
    p.cue(
        "SkelWeight",
        [
            (0.31, -0.039),
            (1.15, 0.224),
            (1.69, 0.18),
            (2.8, -0.238),
            (3.44, -0.19),
            (4.27, 0.05),
            (4.62, -0.012),
        ],
        gain=0.53,
    )
    p.arms(
        (0.38, -1, 1),
        (1.19, 6.3, -3.05),
        (1.74, 3.79, -2.31),
        (2.85, -4.67, 7.09),
        (3.47, -2.34, 4.1),
        (4.21, 2.0, -1.82),
        (4.53, -0.49, 0.63),
    )
    p.cue("MouthForm", [(0.84, 0.45), (1.81, 0.13), (2.81, 0.62), (3.89, 0.31)])
    p.blink(1.78, 3.7)


def _shift(p):
    """Transfer weight through bent knees, then let the shoulders settle."""
    p.cue(
        "SkelWeight",
        [
            (0.23, 0.021),
            (0.84, -0.177),
            (1.27, -0.148),
            (1.76, -0.172),
            (2.62, 0.226),
            (3.16, 0.193),
            (3.66, 0.203),
            (4.18, -0.016),
            (4.47, 0.006),
        ],
    )
    p.cue(
        "SkelCrouch",
        [
            (0.18, 0.002),
            (0.5, 0.028),
            (0.95, 0.006),
            (1.48, 0.011),
            (2.14, 0.038),
            (2.7, 0.007),
            (3.35, 0.011),
            (3.91, 0.025),
            (4.22, 0.003),
        ],
    )
    p.torso(
        (0.34, 0.7, -0.37, -0.28),
        (0.96, -3.7, 0.82, 2.7),
        (1.39, -2.66, 0.37, 2.14),
        (1.97, -2.84, -1.0, 1.96),
        (2.79, 4.78, 1.13, -3.5),
        (3.41, 3.2, 0.47, -2.93),
        (3.78, 3.1, -0.7, -1.96),
        (4.4, -0.37, 0.54, 0.31),
    )
    p.gaze(
        (0.14, -0.17, -0.12),
        (0.47, -0.19, -0.23),
        (1.0, 0.09, 0.064),
        (1.62, 0.14, 0.03),
        (1.83, 0.31, -0.15),
        (2.55, 0.069, 0.12),
        (3.03, -0.113, 0.08),
        (3.85, -0.05, -0.1),
        (4.13, 0.02, 0.02),
    )
    p.head(
        (0.32, -2.0, -3.7, -0.81),
        (0.89, -5.32, 0.93, -4.52),
        (1.31, -3.2, 2.7, -3.21),
        (1.71, -1.14, 0.95, -3.7),
        (2.31, 5.2, -2.82, 1.78),
        (2.92, 7.1, 3.0, 6.24),
        (3.37, 4.7, 1.13, 4.22),
        (3.82, 2.4, -1.62, 3.0),
        (4.3, -0.6, 0.92, -0.5),
    )
    p.arms(
        (0.31, -0.14, -0.5),
        (0.89, -3.31, 5.12),
        (1.43, -1.32, 2.57),
        (1.85, -1.53, 2.86),
        (2.65, 6.22, -3.81),
        (3.18, 3.73, -2.34),
        (3.65, 4.1, -1.9),
        (4.23, -1.17, 1.02),
    )
    p.cue("MouthForm", [(0.63, 0.09), (1.24, 0.41), (2.15, 0.17), (2.9, 0.56), (3.69, 0.35)])
    p.blink(0.51, 2.06)


def _bend(p, stance):
    phases = [
        (0.29, 0),
        (0.64, 0.57),
        (1.0, 1.0),
        (1.42, 0.89),
        (1.76, 0.96),
        (2.28, 0.27),
        (2.51, 0.0),
        (2.81, 0.19),
    ]
    for key in ("ParamSkelCrouch", "ParamSkelKneesIn", "ParamBodyAngleY", "ParamBodyLean"):
        fallback = {"ParamSkelCrouch": 0.075, "ParamBodyAngleY": -3.0, "ParamBodyLean": 0.91}
        p.cue(
            key[5:],
            [
                (t, bend_parameters(stance, x)[key] if stance else fallback.get(key, 0.0) * x * x)
                for t, x in phases
            ],
        )
    p.gaze(
        (0.18, 0.14, 0.04),
        (0.51, 0.16, -0.29),
        (0.93, 0.09, -0.16),
        (1.21, 0.046, 0.29),
        (1.73, 0.04, 0.22),
        (2.13, -0.06, 0.04),
    )
    p.head(
        (0.28, 1.1, 3.0, 1.1),
        (0.9, 4.2, -10.0, -4.4),
        (1.46, 3.0, -6.0, -6.3),
        (1.8, 2.3, -7.0, -4.2),
        (2.4, -1.72, 3.3, 1.11),
        (2.75, 0.22, -0.93, -0.43),
    )
    p.cue("BodyAngleX", [(0.27, -0.23), (0.99, 2.2), (1.67, 1.54), (2.48, -0.64)])
    p.cue("BodyAngleZ", [(0.36, 0.3), (1.06, -1.94), (1.84, -1.04), (2.55, 0.53)])
    p.cue("SkelWeight", [(0.27, -0.024), (0.99, 0.086), (1.84, 0.059), (2.48, -0.032)])
    p.arms(
        (0.25, -0.83, -0.95),
        (1.11, 6.84, 5.96),
        (1.5, 4.68, 4.03),
        (1.82, 5.48, 4.61),
        (2.51, -1.94, -1.63),
        (2.88, 0.49, 0.43),
    )
    p.cue("MouthForm", [(0.33, 0.09), (1.03, 0.33), (1.52, 0.67), (2.48, 0.26)])
    p.blink(0.46, 2.10)


def gestures(params, features, profile):
    """Generate only the motions that the rig can carry."""
    library = set(features.get("motions", []))
    templates = [
        ("template", "Sway", 4.9, _sway, None),
        ("show_shy", "Shy", 3.42, _shy, None),
        ("show_headtilt", "HeadTilt", 2.9, _tilt, None),
        ("show_huff", "Huff", 3.78, _huff, None),
        ("show_wave", "Wave", 3.2, _wave, features),
        ("show_weightshift", "Weight Shift", 4.71, _shift, None),
        (
            "show_softbend",
            "Soft Knee Bend",
            3.19,
            _bend,
            features.get("material_motion", {}).get("stance"),
        ),
    ]
    for key, name, duration, author, data in templates:
        if name not in library and (
            name != "Huff" or not {"ParamAngleX", "ParamMouthForm"} <= params.keys()
        ):
            continue
        p = Performance(name, duration, params, profile)
        if author not in (_bend, _wave):
            author(p)
        else:
            author(p, data)
        if p.tracks:
            yield p.build(key)


async def install(session, params, features, profile):
    from .arm_fit import gesture_limits
    from .material_motion import _edit

    if "Wave" in features.get("motions", []):
        features["acting"]["elbows"] = await gesture_limits(session, features["skeleton"], params)
    entries = (await session.call("modifier", {}, op="stack"))[0]["entries"]
    sway = next(
        (e for e in entries if e["type"] == "motion" and e["config"].get("name") == "Sway"), None
    )
    report = {}
    for clip in gestures(params, features, profile):
        name = clip["name"]
        if name == "Sway":
            if not sway:
                continue
            await _edit(session, sway, {**sway["config"], **clip, "id": sway["config"]["id"]})
        else:
            await session.write("motion", {"clip": clip}, op="put")
        if name not in features["motions"]:
            features["motions"].append(name)
        report[name] = {"duration": clip["duration"], "channels": len(clip["curves"])}
    return report
