"""Measure exported Cubism pendulums and the visible response of independently bound surfaces."""

import hashlib
import json


def measure_drapery(physics_file, native):
    response = native.get("drapery_body_y_pulse", [])
    height = native.get("canvas", [0, 0])[1]
    result = {
        "method": (
            "Two fresh copies of the delivered WASM rig, 100 settling frames, idle disabled, "
            "advanced solvers on. One receives a 16-frame BodyY pulse from 0 to 10 and back. "
            "At 60 Hz the following 90 frames measure the mean vertex travel in the top, middle "
            "and bottom fifths against the stationary copy. For a registered multi-panel "
            "strand these bands cover the entire assembly, from the sole fixed end to the "
            "free tip. Distances are native canvas pixels."
        ),
        "response": response,
        "control_mapping": native.get("drapery_control_source"),
        "mount_envelope_px": round(height * 0.018, 2) if height else None,
        "unstable_mounts": [],
        "flexible_layers": [
            sample["layer"]
            for sample in response
            if sample["profile"] in {"long", "rear", "ribbon", "lock"}
        ],
        "delayed_layers": [],
        "middle_to_tip_delay_layers": [],
    }
    for sample in response:
        peak = sample["peak_displacement_px"]
        if (
            height
            and sample["layer"] in result["flexible_layers"]
            and peak["root"] > result["mount_envelope_px"]
        ):
            result["unstable_mounts"].append(sample["layer"])
        if (
            peak["tip"] >= max(height * 0.001, peak["root"] * 1.4)
            and sample["peak_frame_after_release"]["tip"] >= 2
        ):
            result["delayed_layers"].append(sample["layer"])
            frames = sample["peak_frame_after_release"]
            if frames["tip"] >= frames["middle"] + 2 and peak["middle"] > peak["root"]:
                result["middle_to_tip_delay_layers"].append(sample["layer"])
    if not physics_file.is_file():
        return result
    content = physics_file.read_bytes()
    physics = json.loads(content)
    groups = physics["PhysicsSettings"]
    names = {entry["Id"]: entry["Name"] for entry in physics["Meta"].get("PhysicsDictionary", [])}
    rows = []
    for group in groups:
        inputs = sorted({entry["Source"]["Id"] for entry in group["Input"] if entry["Weight"] > 0})
        rows.append(
            {
                "id": group["Id"],
                "name": names.get(group["Id"], group["Id"]),
                "vertices_including_root": len(group["Vertices"]),
                "inputs": inputs,
                "driven_vertices": sorted(
                    {entry["VertexIndex"] for entry in group["Output"] if entry["Weight"] > 0}
                ),
            }
        )
    result["cubism"] = {
        "physics3_sha256": hashlib.sha256(content).hexdigest(),
        "groups": len(rows),
        "mean_vertices_including_root": (
            round(sum(row["vertices_including_root"] for row in rows) / len(rows), 3) if rows else 0
        ),
        "body_y_groups": sum("ParamBodyAngleY" in row["inputs"] for row in rows),
        "breath_groups": sum("ParamBreath" in row["inputs"] for row in rows),
        "settings": rows,
    }
    return result
