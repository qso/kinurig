"""Measure phase dispersion and differential travel of reviewed rear hair groups."""

from itertools import combinations

import numpy as np


def rear_response(capture, controls, parents):
    """Use semantic identities so that ArtMesh renumbering after splits is harmless."""
    meshes = {p["layer"]: p["mesh"] for p in controls}
    data = capture.get("cursor", {}).get("meshes", {})
    missing = {"status": "not_measured"}
    if (
        capture.get("physics_hz") != 60
        or capture.get("solo")
        or len(set(parents)) < 2
        or not set(parents) <= meshes.keys()
    ):
        return missing
    resolved = {key: data.get(meshes[key], {}) for key in parents}
    bands = {}
    for band in ("top", "middle", "bottom"):
        traces = [m.get("pitch_bands_pct_height", {}).get(band, []) for m in resolved.values()]
        if any(len(t) != 120 for t in traces):
            return missing
        values = np.array(traces, dtype=float)
        if not np.isfinite(values).all() or np.ptp(values, axis=1).min() < 0.01:
            return missing
        peak = values.argmax(axis=1)
        trough = values.argmin(axis=1)
        bands[band] = {
            "highest_frame": dict(zip(parents, peak.tolist(), strict=True)),
            "lowest_frame": dict(zip(parents, trough.tolist(), strict=True)),
            "highest_spread_ms": round(1000 * float(np.ptp(peak)) / 60, 1),
            "lowest_spread_ms": round(1000 * float(np.ptp(trough)) / 60, 1),
            "min_pair_correlation": round(
                min(float(np.corrcoef(a, b)[0, 1]) for a, b in combinations(values, 2)), 5
            ),
        }
    return {
        "status": "measured",
        "sha256": capture["sha256"],
        "video_sha256": capture["video_sha256"],
        "sample_hz": 60,
        "bands": bands,
        "meshes": {
            k: {
                "mesh": meshes[k],
                "pitch_relative_y_pct_height": m["pitch_relative_y_pct_height"],
                "orbit_relative_x_pct_height": m["tip_vs_root_x_pct_height"],
                "orbit_relative_y_pct_height": m["tip_vs_root_y_pct_height"],
            }
            for k, m in resolved.items()
        },
    }
