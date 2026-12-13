"""Editable periodic performances in Live2D parameter space."""

import math

from .profiles import profile_settings

CLIP_ID = "studio_idle"
CLIP_NAME = "Studio Idle"
DURATION_SECONDS = 12


def _wave(amplitude, *, cycles=1, phase=0.0, center=0.0, detail=0.0):
    # All harmonics complete whole periods. Position and velocity coincide at the seam.
    result = []
    for i in range(49):
        t = i * DURATION_SECONDS / 48
        angle = math.tau * cycles * i / 48 + phase
        wave = (1 - detail) * math.sin(angle) + detail * math.sin(3 * angle - math.pi)
        result.append((t, round(center + amplitude * wave, 4)))
    return result


def _blink(phase, *, double):
    keys = [(0, 1)]
    starts = [2.36, 6.96, 10.3] + ([7.28] if double else [])
    for t in sorted(starts):
        t += phase
        keys.extend(
            [
                (t, 1),
                (t + 0.07, 0),
                (t + 0.11, 0),
                (t + 0.22, 1.035 if double else 1),
                (t + 0.28, 1),
            ]
        )
    return [*keys, (DURATION_SECONDS, 1)]


def fit_motion_ranges(clip, parameters):
    """Keep the timing and relative shape of a performance on the actual character."""
    if not isinstance(parameters, dict):
        return clip
    for curve in clip["curves"]:
        data = parameters.get(curve["parameter"])
        if not isinstance(data, dict) or "min" not in data or "max" not in data:
            continue
        low, high = data["min"], data["max"]
        neutral = min(high, max(low, data.get("default", 0)))
        values = [key["value"] for key in curve["keys"]]
        up = max(0, max(values) - neutral)
        down = max(0, neutral - min(values))
        pos = min(1, (high - neutral) / up) if up else 1
        neg = min(1, (neutral - low) / down) if down else 1
        for key in curve["keys"]:
            value = key["value"] - neutral
            key["value"] = min(high, max(low, neutral + value * (pos if value >= 0 else neg)))
    return clip


def fitted_gesture(name, parameters):
    """Stage an accent on supported joints when a stock clip exceeds their range."""
    tracks = {
        "Shy": {
            "ParamAngleY": -7,
            "ParamAngleX": 3.5,
            "ParamAngleZ": -3.2,
            "ParamBodyAngleZ": -1.8,
            "ParamMouthForm": 0.20,
        },
        "HeadTilt": {
            "ParamAngleZ": 8,
            "ParamAngleX": -3.4,
            "ParamBodyAngleZ": 2.4,
            "ParamBrowRY": 0.12,
        },
        "Wave": {
            "ParamArmLA": 27,
            "ParamArmLB": 20,
            "ParamAngleZ": -4.5,
            "ParamBodyAngleZ": -2.1,
            "ParamMouthForm": 0.25,
        },
    }[name]
    duration = 3.2
    curves = []
    for parameter, amplitude in tracks.items():
        if parameter not in parameters:
            continue
        bounds = parameters[parameter]
        neutral = bounds.get("default", 0)
        if amplitude > 0 and bounds["max"] <= neutral or amplitude < 0 and bounds["min"] >= neutral:
            amplitude = -amplitude
        keys = []
        for frame in range(49):
            phase = frame / 48
            value = amplitude * math.sin(math.pi * phase) ** 2
            if name == "Wave" and parameter == "ParamArmLB":
                value *= 0.75 + 0.25 * math.cos(phase * 6 * math.pi)
            keys.append({"time": round(duration * phase, 5), "value": round(neutral + value, 5)})
        curves.append({"parameter": parameter, "keys": keys})
    return fit_motion_ranges(
        {
            "id": "show_" + name.lower(),
            "name": name,
            "duration": duration,
            "loop": False,
            "fps": 60,
            "curves": curves,
        },
        parameters,
    )


def ambient_clip(*, long_tail=False, interactive=False, motion_profile="lively", parameters=None):
    profile = profile_settings(motion_profile)
    if interactive:
        # Interactive idle ("Studio Follow") drives ZERO head/body sway so hair,
        # ribbons, skirt and bust come to a complete, serene rest once the pointer stops.
        tracks = {
            "ParamBreath": _wave(0.22, cycles=2, center=0.50, phase=-1.25),
            "ParamEyeLOpen": _blink(0, double=motion_profile != "calm"),
            "ParamEyeROpen": _blink(0.014, double=motion_profile != "calm"),
            "ParamMouthForm": _wave(0.05, phase=-1.45, center=0.12),
        }
    else:
        hx, hy, hz = profile.idle_head
        bx, by, bz = profile.idle_body
        tracks = {
            "ParamAngleX": _wave(hx, phase=-0.6, detail=0.12),
            "ParamAngleY": _wave(hy, cycles=2, phase=-0.93, detail=0.11),
            "ParamAngleZ": _wave(hz, phase=-0.4, detail=0.07),
            "ParamBodyAngleX": _wave(bx, phase=-0.88, detail=0.08),
            "ParamBodyAngleY": _wave(by, cycles=2, phase=-1.24),
            "ParamBodyAngleZ": _wave(bz, phase=-0.96),
            "ParamBodyLean": _wave(by * 0.55, cycles=2, phase=-1.4),
            "ParamBreath": _wave(0.425, cycles=3, center=0.525, phase=-1.25),
            "ParamEyeLOpen": _blink(0, double=motion_profile != "calm"),
            "ParamEyeROpen": _blink(0.014, double=motion_profile != "calm"),
            "ParamBrowLY": _wave(0.10, cycles=2, phase=-0.4, center=0.05),
            "ParamBrowRY": _wave(0.08, cycles=2, phase=-0.63, center=0.05),
            "ParamMouthForm": _wave(0.18, phase=-1.45, center=0.16),
        }
        if motion_profile == "dancer":
            # Keep leg motion subtle in ambient idle; avoid stacking ParamSkelCrouch
            # on top of ParamBodyAngleY so straight standing legs stay poised.
            tracks.update(
                {
                    "ParamSkelWeight": _wave(0.18, phase=-0.92),
                    "ParamArmLA": _wave(5.5, center=4.5, phase=-1.2),
                    "ParamArmRA": _wave(6.5, center=5.5, phase=1.3),
                    "ParamArmLB": _wave(5.0, center=4.0, phase=-1.48),
                    "ParamArmRB": _wave(5.5, center=4.0, phase=0.99),
                }
            )
        # Hold a point of attention instead of tracing an ellipse. The eyes
        # acquire a new target before the head catches up. Smaller corrections
        # coincide with blink closures. The loop opens and closes on a hold.
        gaze = [
            (0, 0.01, -0.02),
            (0.43, 0.01, -0.02),
            (0.55, 0.26, 0.06),
            (1.02, 0.25, 0.065),
            (2.34, 0.17, 0.08),
            (2.45, 0.075, 0.025),
            (3.30, 0.06, 0.02),
            (3.45, 0.14, -0.09),
            (4.63, 0.115, -0.08),
            (4.76, -0.066, -0.04),
            (6.05, -0.04, -0.045),
            (6.18, -0.29, 0.12),
            (6.96, -0.28, 0.11),
            (7.12, -0.17, 0.055),
            (8.55, -0.15, 0.04),
            (8.66, -0.08, -0.065),
            (9.93, -0.055, -0.06),
            (10.34, -0.055, -0.06),
            (10.44, 0.01, -0.02),
            (DURATION_SECONDS, 0.01, -0.02),
        ]
        amount = 0.60 if motion_profile == "calm" else 1
        tracks["ParamEyeBallX"] = [(t, round(x * amount, 4)) for t, x, _ in gaze]
        tracks["ParamEyeBallY"] = [(t, round(y * amount, 4)) for t, _, y in gaze]
    if parameters is not None:
        # Omit unavailable body parts, e.g. an upper-body avatar with no knees.
        tracks = {p: keys for p, keys in tracks.items() if p in parameters}
    return fit_motion_ranges(
        {
            "id": "studio_follow" if interactive else CLIP_ID,
            "name": "Studio Follow" if interactive else CLIP_NAME,
            "duration": DURATION_SECONDS,
            "loop": True,
            "fps": 60,
            "curves": [
                {"parameter": param, "keys": [{"time": round(t, 4), "value": v} for t, v in keys]}
                for param, keys in tracks.items()
            ],
        },
        parameters,
    )


def motion_summary(long_tail=False, motion_profile="lively", parameters=None):
    clip = ambient_clip(long_tail=long_tail, motion_profile=motion_profile, parameters=parameters)
    ranges = {}
    for curve in clip["curves"]:
        values = [key["value"] for key in curve["keys"]]
        ranges[curve["parameter"]] = [min(values), max(values)]
    return {
        "clip": clip["name"],
        "seconds": clip["duration"],
        "profile": motion_profile,
        "head_degrees": {p: v for p, v in ranges.items() if p.startswith("ParamAngle")},
        "ranges": ranges,
    }


def grounded_clips(parameters, stance=None):
    """Short editable accent poses with planted feet and a soft knee on the free side."""
    clips = [
        (
            "show_weightshift",
            "Weight Shift",
            4.8,
            {
                "ParamSkelWeight": (0.24, 0),
                "ParamSkelTwist": (0.055, 0.06),
                "ParamBodyAngleX": (2.6, 0.05),
                "ParamBodyAngleZ": (-1.8, 0.04),
                "ParamAngleX": (5.5, -0.04),
                "ParamAngleZ": (2.2, 0.02),
                "ParamArmLA": (3.5, 0.03),
                "ParamArmRA": (-3.5, 0.04),
            },
        ),
        (
            "show_softbend",
            "Soft Knee Bend",
            3.2,
            {
                "ParamSkelCrouch": (0.075, 0.02),
                "ParamSkelWeight": (0.10, -0.04),
                "ParamBodyAngleY": (-1.6, 0.05),
                "ParamAngleY": (-4.0, 0.02),
                "ParamArmLA": (3.8, 0.06),
                "ParamArmRA": (3.2, 0.08),
            },
        ),
    ]
    from .stance_projection import bend_parameters

    if stance:
        clips[1][3].update({k: (0, 0) for k in bend_parameters(stance, 0)})
    result = []
    for clip_id, name, duration, tracks in clips:
        curves = []
        for parameter, (amplitude, delay) in tracks.items():
            if parameter not in parameters:
                continue
            keys = []
            for i in range(33):
                fraction = i / 32
                # A smooth zero envelope preserves the base pose and velocity at entry/exit.
                envelope = math.sin(math.pi * fraction) ** 2
                value = amplitude * envelope
                if name == "Weight Shift":
                    value *= math.sin(math.tau * (fraction - delay))
                else:
                    value *= 0.9 + 0.1 * math.cos(math.tau * (fraction - 0.5 - delay))
                if stance and clip_id == "show_softbend":
                    value = bend_parameters(stance, envelope).get(parameter, value)
                    value = max(
                        parameters[parameter]["min"], min(parameters[parameter]["max"], value)
                    )
                keys.append({"time": round(duration * fraction, 5), "value": round(value, 5)})
            curves.append({"parameter": parameter, "keys": keys})
        result.append(
            {
                "id": clip_id,
                "name": name,
                "duration": duration,
                "loop": False,
                "fps": 60,
                "curves": curves,
            }
        )
    return [fit_motion_ranges(clip, parameters) for clip in result]
