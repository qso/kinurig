"""Check full-body leg poise and torso excursion across BodyAngleX/Y/Z."""

from __future__ import annotations

import subprocess
from pathlib import Path

from .native_solver import sample_native


def evaluate_body_stance(measured: dict) -> dict:
    """Apply universal anatomical guardrails to measured full-body sweep metrics."""
    if measured.get("status") != "measured":
        return measured
    summary = measured["summary"]
    rest_gap = measured.get("rest_min_leg_gap_px", 0.0)
    # If legs are separate at rest, they must never cross/buckle past each other.
    # If legs already touch at rest, allow only tiny overlap change.
    allowed_min_gap = -2.0 if rest_gap >= 0 else rest_gap - 6.0
    checks = {
        "legs_no_crossover": summary["worst_min_leg_gap_px"] >= allowed_min_gap
        and summary["max_leg_gap_drop_ratio"] <= 0.035,
        "leg_shape_fidelity": summary["max_leg_shape_error"] <= 0.085,
        "body_sway_bounded": summary["max_torso_shift_leg_ratio"] <= 0.145,
        "body_drop_bounded": summary["max_torso_drop_leg_ratio"] <= 0.045,
    }
    if "max_knee_drift_leg_ratio" in summary:
        checks["knee_side_travel"] = summary["max_knee_drift_leg_ratio"] <= 0.055
    # This is a registration screen in neutral leg-length units, not an alpha
    # overlap test. Only apply when a front waist mesh spans both legs.
    if "max_hip_slip_leg_ratio" in summary:
        checks["hip_registration"] = summary["max_hip_slip_leg_ratio"] <= 0.04
    return {
        **measured,
        "status": "pass" if all(checks.values()) else "review",
        "checks": checks,
    }


def measure_body_stance(web: Path) -> dict:
    script = Path(__file__).with_name("body_stance.cjs")
    try:
        measured = sample_native(web, script)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        return {
            "status": "not_measured",
            "reason": (getattr(error, "stderr", None) or str(error))[:500],
        }
    return evaluate_body_stance(measured)


def measure_turn_response(web: Path) -> dict:
    """Drive a repeatable turn and measure residual relative motion, without an idle loop."""
    script = Path(__file__).with_name("turn_response.cjs")
    try:
        return sample_native(web, script, config_keys=("partControls",))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        return {
            "status": "not_measured",
            "reason": (getattr(error, "stderr", None) or str(error))[:500],
        }
