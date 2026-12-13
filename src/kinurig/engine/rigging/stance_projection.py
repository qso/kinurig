"""Side-view two-link knee projection for a front-facing, feet-planted character."""

import math


def project_bend(upper, lower, degrees):
    """Return vertical loss of reach and knee depth from the hip to ankle line."""
    angle = math.radians(degrees)
    reach = math.hypot(upper + lower * math.cos(angle), lower * math.sin(angle))
    return upper + lower - reach, upper * lower * math.sin(angle) / reach


def planted_stance(skeleton, params):
    if not skeleton.get("enabled") or not {"ParamSkelKneesIn", "ParamSkelCrouch"} <= params.keys():
        return None
    pairs = {}
    for b in skeleton["bones"]:
        if b["role"] in ("THIGH", "SHIN") and b.get("side") in ("LEFT", "RIGHT"):
            pairs.setdefault(b["side"], {})[b["role"]] = b
    if len(pairs) != 2 or any(len(x) != 2 for x in pairs.values()):
        return None
    lengths = [
        sum(math.dist(pair[k]["head"], pair[k]["tail"]) for pair in pairs.values()) / 2
        for k in ("THIGH", "SHIN")
    ]
    gap = abs(pairs["LEFT"]["THIGH"]["tail"][0] - pairs["RIGHT"]["THIGH"]["tail"][0])
    if min(lengths) <= 0 or gap <= 0:
        return None
    ratio = gap / lengths[0]
    # Limit lateral travel before projecting knee flexion. An in-plane
    # solver exaggerates foreshortening by spreading the knees outwards.
    limits = {
        "ParamSkelCrouch": min(0.125, 0.32 * ratio),
        "ParamSkelKneesIn": min(0.044, 0.095 * ratio),
    }
    limits = {k: round(min(params[k]["max"], v), 5) for k, v in limits.items()}
    if min(limits.values()) <= 0:
        return None
    peak = min(0.095, limits["ParamSkelCrouch"] * 0.94)
    # The generated skeleton's crouch drops the hip by about 10% of
    # leg reach at unit input. Solve the inverse triangle for a soft bend.
    a, b = lengths
    reach = (a + b) * (1 - 0.1 * peak)
    angle = math.degrees(math.acos(max(-1, min(1, (reach**2 - a * a - b * b) / (2 * a * b)))))
    drop, depth = project_bend(a, b, angle)
    return {
        "lengths": lengths,
        "peak_flexion_deg": angle,
        "drop_px": drop,
        "knee_depth_px": depth,
        "limits": limits,
    }


def bend_parameters(stance, phase):
    phase = max(0.0, min(1.0, phase))
    drop, depth = project_bend(*stance["lengths"], phase * stance["peak_flexion_deg"])
    flex = max(0.0, min(1.0, drop / stance["drop_px"]))
    return {
        "ParamSkelCrouch": min(
            stance["limits"]["ParamSkelCrouch"], 10 * drop / sum(stance["lengths"])
        ),
        "ParamSkelKneesIn": 0.78
        * stance["limits"]["ParamSkelKneesIn"]
        * depth
        / stance["knee_depth_px"],
        "ParamBodyAngleY": -4.6 * flex,
        "ParamBodyLean": 1.1 * flex,
        "ParamAngleY": -6 * phase,
    }
