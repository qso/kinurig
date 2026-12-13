"""Creative motion settings. Values are in the native PSD2Live parameter units."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MotionProfile:
    head: tuple[float, float, float]
    body: tuple[float, float, float]
    eye_open: float
    idle_head: tuple[float, float, float]
    idle_body: tuple[float, float, float]
    swing_gain: float
    style: int
    turn: float
    look: float
    perspective: float
    depth: float


PROFILES = {
    "calm": MotionProfile(
        (18, 12, 8), (4, 3, 3), 1.1, (4.0, 2.0, 1.5), (1.5, 1.0, 1.2), 0.78, 0, 36, 70, 6, 76
    ),
    "lively": MotionProfile(
        (30, 22, 20), (7, 6, 6), 1.5, (10.8, 5.8, 5.5), (3.2, 2.4, 2.8), 1.15, 0, 43, 78, 12, 84
    ),
    "dancer": MotionProfile(
        (35, 25, 24), (8, 7, 7), 1.8, (13.0, 7.0, 6.5), (4.2, 2.8, 3.5), 1.38, 0, 46, 82, 15, 88
    ),
}


def profile_settings(name):
    try:
        return PROFILES[name]
    except KeyError:
        raise ValueError(f"未知动态档位 {name!r}，可选 calm、lively、dancer") from None
