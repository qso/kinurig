"""Silk-damped physics tuning and water-balloon dual-axis bust physics via PSD2Live modifiers.

Benchmarked against commercial Live2D references (Xiyu: mobility~0.83-0.85, delay~0.80,
acceleration~0.80, radius=10) so hair/ribbons/skirts settle cleanly when the cursor stops
instead of oscillating like stiff jelly, while ParamBustX/Y receive smooth water-balloon bounce.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path


def _damp_segments(segments: list[dict], *, max_mob=0.83, max_acc=0.88, min_del=0.82) -> bool:
    changed = False
    for seg in segments:
        mob = float(seg.get("mobility", 0.85))
        acc = float(seg.get("acceleration", 1.0))
        dl = float(seg.get("delay", 0.8))
        new_mob = min(mob, max_mob)
        new_acc = max(0.70, min(acc, max_acc))
        new_del = max(min_del, min(dl if dl > 0.35 else 0.85, 1.08))
        if abs(new_mob - mob) > 1e-3 or abs(new_acc - acc) > 1e-3 or abs(new_del - dl) > 1e-3:
            seg["mobility"] = round(new_mob, 3)
            seg["acceleration"] = round(new_acc, 3)
            seg["delay"] = round(new_del, 3)
            changed = True
    return changed


async def bind_bust_physics(session, params: dict, *, panels=(), profile="calm") -> dict:
    """Add native physics modifiers driving ParamBustX / ParamBustY with water-balloon bounce."""
    stack, _ = await session.call("modifier", {}, op="stack")
    existing_ids = {
        e["config"].get("id") for e in stack.get("entries", []) if e.get("type") == "physics"
    }
    bust_entry = next(
        (e for e in stack.get("entries", []) if e.get("type") == "body.bust"),
        None,
    )
    bust_mesh = next(
        (
            c["id"]
            for c in (bust_entry or {}).get("contributions", [])
            if c.get("kind") == "mesh" and c.get("id")
        ),
        None,
    )
    if not bust_mesh:
        return {"groups": [], "errors": {"bust": "No active body.bust mesh target found"}}
    # A segmented bodice has much shorter deformable spans than a full torso.
    # Only amplify when the compiler actually bound both fitted panels to the
    # bust. Keep the solver and its return time unchanged for single-piece art.
    bound = {c["id"] for c in bust_entry["contributions"] if c.get("kind") == "mesh"}
    sides = {side for mesh, side in panels if mesh in bound}
    gain = 1.0
    if {"left", "right"} <= sides:
        gain = {"calm": 1.0, "lively": 1.6, "dancer": 2.35}[profile]
    created = []
    errors = {}
    specs = [
        (
            "BustWaterX",
            "水球胸 横向",
            "ParamBustX",
            [
                # In the generated rig, positive yaw and BustX both move the mesh
                # right. Invert the driver so inertia trails the accelerating torso.
                {"parameter": "ParamBodyAngleX", "type": "x", "weight": 48.0, "reflect": True},
                {"parameter": "ParamAngleX", "type": "x", "weight": 22.0, "reflect": True},
                {"parameter": "ParamBodyAngleZ", "type": "angle", "weight": 20.0, "reflect": True},
                {"parameter": "ParamAngleZ", "type": "angle", "weight": 10.0, "reflect": True},
            ],
            {
                "position": {"min": -10.0, "default": 0.0, "max": 10.0},
                "angle": {"min": -20.0, "default": 0.0, "max": 20.0},
            },
            0.78,
            0.84,
            0.78,
            0.68,
        ),
        (
            "BustWaterY",
            "水球胸 上下",
            "ParamBustY",
            [
                # Positive pitch and hop raise the torso, lean and knee flexion
                # lower it. Feed their signed displacement to the lateral pendulum.
                # Keep breath out of the spring. Portraits have no leg channels.
                {"parameter": "ParamBodyAngleY", "type": "x", "weight": 27.0, "reflect": True},
                {"parameter": "ParamAngleY", "type": "x", "weight": 8.0, "reflect": True},
                {"parameter": "ParamBodyLean", "type": "x", "weight": 13.0},
                {"parameter": "ParamSkelCrouch", "type": "x", "weight": 32.0},
                {"parameter": "ParamSkelHop", "type": "x", "weight": 20.0, "reflect": True},
            ],
            {
                "position": {"min": -10.0, "default": 0.0, "max": 10.0},
                "angle": {"min": -20.0, "default": 0.0, "max": 20.0},
            },
            0.78,
            0.84,
            0.78,
            0.78,
        ),
    ]
    for gid, name, out_param, raw_inputs, norm, mobility, delay, accel, scale in specs:
        if out_param not in params or gid in existing_ids:
            continue
        inputs = [dict(inp) for inp in raw_inputs if inp["parameter"] in params]
        if not inputs:
            continue
        total_w = sum(i["weight"] for i in inputs)
        if total_w > 0:
            for inp in inputs:
                inp["weight"] = round(inp["weight"] * 100.0 / total_w, 2)
        config = {
            "id": gid,
            "name": name,
            "inputs": inputs,
            "outputs": [{"parameter": out_param, "vertex": 2, "scale": round(scale * gain, 5)}],
            "segments": [
                {"length": 5.0, "mobility": mobility, "delay": delay, "acceleration": accel},
                {"length": 5.0, "mobility": mobility, "delay": delay, "acceleration": accel},
            ],
            "normalization": norm,
        }
        try:
            await session.write(
                "modifier",
                {
                    "type": "physics",
                    "targets": [{"kind": "mesh", "id": bust_mesh}],
                    "config": config,
                },
                op="add",
            )
            created.append(gid)
        except RuntimeError as exc:
            errors[gid] = str(exc)[:240]
    return {"groups": created, "errors": errors, "panel_gain": gain, "mesh_targets": sorted(bound)}


async def polish_silk_physics(session) -> dict:
    """Damp over-lively hair/cloth/ribbon physics modifiers in-place for smooth commercial settling."""
    stack, _ = await session.call("modifier", {}, op="stack")
    tuned = []
    errors = {}
    for entry in stack.get("entries", []):
        if not entry.get("effective_enabled", True):
            continue
        mtype = entry.get("type", "")
        mid = entry.get("id")
        config = copy.deepcopy(entry.get("config") or {})
        updated = False

        if mtype == "physics":
            gid = str(config.get("id") or "")
            name = str(config.get("name") or "")
            if gid.startswith(("BustWater", "PhysicsEye")):
                continue
            low = (gid + " " + name).lower()
            if any(
                skip in low for skip in ("eye", "brow", "mouth", "gaze", "blink", "jelly", "bust")
            ):
                continue
            if _damp_segments(config.get("segments") or []):
                updated = True
        elif mtype in {"outfit.ribbons", "outfit.skirt", "outfit.creature", "hair/chains"}:
            phys_map = config.get("physics")
            if isinstance(phys_map, dict):
                for group in phys_map.values():
                    if isinstance(group, dict) and _damp_segments(group.get("segments") or []):
                        updated = True

        if not updated:
            continue
        try:
            await session.write(
                "modifier",
                {"id": mid, "type": mtype, "config": config},
                op="update",
            )
            tuned.append(mid)
        except RuntimeError as exc:
            errors[mid] = str(exc)[:200]
    return {"tuned_groups": len(tuned), "ids": tuned, "errors": errors}


def simulation_limits(identifier):
    """Bound the fast one-node surrogate, leaving authored chains untouched."""
    if not any(
        k in identifier for k in ("modifier:Silk:", "modifier:Locks:", "modifier:Hem:", "ParamSim")
    ):
        return None
    hem = "Hem" in identifier

    def limit(key, value):
        if key == "Scale":
            cap = 46 if hem else 55
            return max(-cap, min(value, cap))
        if key == "Delay":
            return max(0.85, value)
        return min(value, {"Mobility": 0.78 if hem else 0.80, "Acceleration": 0.88}[key])

    return limit


def polish_exported_physics3(physics3_path: Path) -> dict:
    """Apply identical physical limits to the exported VTS package and Web PHYS."""
    if not physics3_path.is_file():
        return {"tuned": 0}
    data = json.loads(physics3_path.read_text(encoding="utf-8"))
    tuned = 0
    for group in data.get("PhysicsSettings", []):
        outs = [str(o.get("Destination", {}).get("Id", "")) for o in group.get("Output", [])]
        limits = simulation_limits(" ".join([group.get("Id", ""), *outs]))
        if not limits:
            continue
        changed = False
        for row in group.get("Vertices", [])[1:] + group.get("Output", []):
            for field in ("Mobility", "Delay", "Acceleration", "Scale"):
                if field in row:
                    new = limits(field, row[field])
                    changed |= row[field] != new
                    row[field] = new
        tuned += int(changed)
    if tuned:
        physics3_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return {"tuned": tuned}
