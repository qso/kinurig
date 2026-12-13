"""Separate large, pinned hem inertia from small wrinkles in the simulated mesh."""

from __future__ import annotations

import hashlib


async def author_garment_motion(session, simulations, parameters, profile, *, layer_info=None):
    """Attach a two-stage lateral cage to proven free panels, never to fitted shorts.

    Use the same layer and mesh registrations as the simulator. Each panel has
    its own fulcrum, so a rear train can settle after the front pleats.
    """
    from .part_controls import _base_meshes

    stack, _ = await session.call("modifier", {}, op="stack")
    existing = {row["config"].get("id") for row in stack["entries"]}
    # A ribbon already has chain physics under outfit.ribbons, sometimes
    # alongside a simulation. Reduce leverage there instead of stacking sway.
    for row in stack["entries"]:
        if row["type"] != "outfit.ribbons" or not row.get("effective_enabled", True):
            continue
        config = row["config"]
        values = config.setdefault("values", {})
        cap = {"calm": 62, "lively": 75, "dancer": 85}[profile]
        if values.get("swing", 0) > cap:
            values["swing"] = cap
            await session.write(
                "modifier", {"id": row["id"], "type": row["type"], "config": config}, op="update"
            )

    inputs = [
        {"parameter": pid, "type": typ, "weight": weight}
        for pid, typ, weight in [
            ("ParamBodyAngleX", "x", 56.0),
            ("ParamAngleX", "x", 16.0),
            ("ParamBodyAngleZ", "angle", 28.0),
        ]
        if pid in parameters
    ]
    result = []
    if not inputs:
        return result
    for sim in simulations:
        tail = sim["id"] in {"Silk", "WeightedSilk"}
        if sim["id"] != "Hem" and not (tail and profile == "dancer"):
            continue
        for layer, mesh in zip(sim["layers"], sim["meshes"], strict=True):
            key = hashlib.sha256(layer.encode()).hexdigest()[:10]
            channel = "SilkTip" if tail else "Hem"
            control = "Param" + channel + key
            label = ("垂饰末梢 · " if tail else "裙摆回落 · ") + layer
            if channel + "Cage" + key in existing:
                continue
            bounds, _ = await session.call(
                "workspace_call",
                {"target": "mesh:" + mesh, "limit": 1},
                operation="mesh_get_topology",
            )
            l, t, r, b = bounds["bounds"]
            if b <= t or r <= l:
                continue
            # The fitted mesh may live in a nearly square parent coordinate
            # system. Choose material proportions in the original canvas,
            # but author the bend in the local coordinate system below.
            x0, y0, x1, y1 = (layer_info or {}).get(layer, {}).get("bounds", bounds["bounds"])
            aspect = (y1 - y0) / max(x1 - x0, 1e-6)
            # Keep the belt and the occlusion seam fixed. Longer pieces
            # store more energy and receive the slower distal chain.
            pin = 0.30 if aspect > 1 else 0.44
            angle = {"calm": 3.5, "lively": 6.5, "dancer": 9.0}[profile]
            drivers = inputs
            n = 4 if aspect > 1 else 3
            span = 14 if aspect > 1 else 10
            if tail:
                # The simulated ribbon moves as a unit on some exports. Give
                # the free end its own inertia, leaving the knot and middle
                # entirely under the native cloth solver.
                if aspect < 2:
                    continue
                # The lower edge initially trails the parent bend. A positive
                # copy reinforces the first impulse instead of propagating it.
                pin, angle, n, span = 0.55, -12, 5, 15
                drivers = [
                    {"parameter": pid, "type": "x", "weight": w, "reflect": reverse}
                    for pid, w, reverse in [
                        ("ParamBodyAngleX", 36.0, False),
                        ("ParamBodyAngleY", 40.0, False),
                        ("ParamAngleX", 10.0, False),
                        ("ParamSkelCrouch", 14.0, True),
                    ]
                    if pid in parameters
                ]
                if not drivers:
                    continue
                total = sum(row["weight"] for row in drivers)
                for row in drivers:
                    row["weight"] *= 100 / total
            await session.write(
                "swing",
                {
                    "id": channel + "Cage" + key,
                    "name": label,
                    "targets": [mesh],
                    "fulcrum": "top",
                    "kind": "lateral",
                    "segments": 1,
                    "magnitude": 0.0,
                    "physics_enabled": False,
                },
                op="put",
            )
            parent = (await _base_meshes(session))[layer]["parentId"]
            await session.write(
                "author_axis",
                {
                    "parameter": {"id": control, "name": label},
                    "shapes": [
                        {
                            "target": "warp:" + parent,
                            "value": sign,
                            "operations": [
                                {
                                    "type": "arc",
                                    "degrees": angle * sign,
                                    "root": [(l + r) / 2, t],
                                    "tip": [(l + r) / 2, b],
                                    "root_pin": pin,
                                }
                            ],
                        }
                        for sign in (-1, 1)
                    ],
                },
            )
            await session.write(
                "modifier",
                {
                    "type": "physics",
                    "targets": [{"kind": "mesh", "id": mesh}],
                    "config": {
                        "id": channel + "Lag" + key,
                        "name": label,
                        "inputs": drivers,
                        "outputs": [
                            {"parameter": control, "vertex": n, "scale": 4.0 if tail else 1.45}
                        ],
                        "segments": [
                            {
                                "length": span / n,
                                "delay": 0.85,
                                "mobility": 0.76 + i * 0.02,
                                "acceleration": 0.82,
                            }
                            for i in range(n)
                        ],
                        "normalization": {
                            "position": {"min": -10.0, "default": 0.0, "max": 10.0},
                            "angle": {"min": -18.0, "default": 0.0, "max": 18.0},
                        },
                    },
                },
                op="add",
            )
            result.append(
                {
                    "layer": layer,
                    "mesh": mesh,
                    "parameter": control,
                    "segments": n,
                    "root_pin": pin,
                    "angle": angle,
                }
            )
    return result
