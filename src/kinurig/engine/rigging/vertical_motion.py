"""Two independently timed longitudinal modes on the same native warp.

The root stays attached. A cut strand starts partway down the parent, so
evaluate the common displacement at its cut as well as its free end.
"""

from .material_motion import _edit, _inputs, _links


def _flex(target, depth, sign, amount, curve):
    start, stop = depth
    length = stop - start
    if length <= 0:
        raise ValueError(f"Empty depth interval on {target}")

    def profile(t):
        return t * (1 - curve * (1 - t))

    # The endpoints are the secant of the global profile. Correct its
    # midpoint on the warp's central control row. A local unit is the
    # height of this cut, not the height of the full parent.
    gain = sign * amount / length
    first, last = profile(start), profile(stop)
    offset = profile((start + stop) / 2) - (first + last) / 2
    operations = [
        {"type": "scale", "factors": [1, 1 + gain * (last - first)], "pivot": [0.5, 0]},
        {
            "type": "translate",
            "delta": [0, gain * offset],
            "selection": {"rect": [-0.1, 0.27, 1.1, 0.73]},
        },
    ]
    if start:
        operations.append({"type": "translate", "delta": [0, gain * first]})
    return {"target": target, "value": sign, "operations": operations}


def _lift_chain(hair):
    # Chain lengths taper to allow direction changes to travel to the tip.
    lengths = [15, 10, 8] if hair else [12, 11, 10]
    rows = _links(lengths, 0.92, 0.85, 0.90)
    if hair:
        rows[0].update(mobility=0.926, acceleration=0.95)
        rows[1].update(mobility=0.90, acceleration=0.95)
        rows[2].update(mobility=0.88, delay=0.95, acceleration=0.85)
    return rows


def flex_profile(hair):
    return (0.057, 0.82) if hair else (0.063, 1.10)


async def author_lift(session, title, prefix, lift, items, params):
    """Mount the primary lift and delayed bend before linking physics."""
    from .flow_mesh import paired_axes

    amount, curve = flex_profile(prefix == "ParamLocks")
    bend = [
        _flex(row["vertical"], row["depth"], sign, amount, curve)
        for row in items
        for sign in (-1, 1)
    ]
    await paired_axes(
        session,
        (prefix + "Float", title + " · 起落", lift),
        (prefix + "Flex", title + " · 末段弯曲", bend),
        params,
    )


async def bind_vertical(session, surfaces, params):
    """Connect the two authored longitudinal modes to separate particles."""
    if "ParamAngleY" not in params:
        return {}
    entries = (await session.call("modifier", {}, op="stack"))[0]["entries"]
    groups = {e["config"]["id"]: e for e in entries if e["type"] == "physics"}
    report = {}
    for prefix, title in (("Locks", "后发"), ("Skirt", "后裙")):
        hair = prefix == "Locks"
        items = {
            mesh: row
            for mesh, row in surfaces.items()
            if row["role"] != "pleat" and (row["role"] != "train") == hair
        }
        group = groups.get(prefix + "Buoyancy")
        if not items or not group:
            continue
        cfg = group["config"]
        base = cfg["outputs"][0]
        if base["parameter"] != "Param" + prefix + "Float":
            raise ValueError(f"Unexpected lift channel in {prefix}")
        axis = "Param" + prefix + "Flex"
        amount, curve = flex_profile(hair)
        lag = {
            "parameter": axis,
            "vertex": 3,
            "reflect": True,
            "scale": 1.01 if hair else 0.74,
            "weight": 100,
        }
        if hair:
            # Avoid a single high-gain last particle pinning the whole sheet
            # at +/-1 under rapid pitch reversals. Sample two different joints.
            base.update(vertex=2, scale=1.015, reflect=True)
            cfg["segments"] = _lift_chain(True)
            # Keep a residual wave for weight shifts and crouches even with
            # a level gaze. Share the available travel with head pitch.
            cfg["inputs"] = _inputs(
                [("ParamAngleY", "x", 76), ("ParamBodyAngleY", "x", 24)], params
            )
            cfg["normalization"]["position"] = {"min": -9.6, "default": 0, "max": 9.6}
            cfg["outputs"] = [base, lag]
        else:
            cfg["segments"] = _links([10], 0.89, 0.84, 1.14)
            base.update(scale=1.91)
            cfg["normalization"]["position"] = {"min": -24, "default": 0, "max": 24}
            await session.write(
                "modifier",
                {
                    "type": "physics",
                    "targets": [{"kind": "mesh", "id": next(iter(items))}],
                    "config": {
                        "id": "SkirtBend",
                        "name": "后裙 · 延迟起落",
                        "inputs": [
                            {
                                "parameter": "ParamAngleY",
                                "type": "x",
                                "weight": 100,
                                "reflect": False,
                            }
                        ],
                        "segments": _lift_chain(False),
                        "outputs": [lag],
                        "normalization": {
                            "position": {"min": -9.6, "default": 0, "max": 9.6},
                            "angle": {"min": -24, "default": 0, "max": 24},
                        },
                    },
                },
                op="add",
            )
        await _edit(session, group, cfg)
        report[axis] = {
            "layers": list(items),
            "amount": amount,
            "curvature": curve,
            "lift": base,
            "tip": lag,
        }
    return report


async def _anchors(session, target, key):
    """Read back the committed control rows, including the two off-axis slices."""
    import numpy as np

    page = (
        await session.call(
            "workspace_call",
            {"target": target, "coordinate": key, "detail": "points", "limit": 256},
            operation="warp_get_controls",
        )
    )[0]
    shape = (page["rows"] + 1, page["columns"] + 1, 2)
    anchors = np.full(shape, np.nan)
    for point in page["controls"]:
        if point["kind"] == "anchor":
            anchors[point["row"], point["column"]] = [point["x"], point["y"]]
    if not np.isfinite(anchors).all():
        raise ValueError(f"读取不到完整的纵向控制网格 {target}")
    return anchors


async def audit_vertical(session, report):
    """A purely vertical authored key must leave every column in place.

    A composed key can be accepted by the editor with a permuted control
    lattice. Its outer corners still look correct. Read *all* anchors after
    compilation and rebuild only those keys in a single explicit transaction.
    """
    import itertools

    import numpy as np

    from .flow_mesh import apply
    from .follow_through import _band

    count = 0
    repaired = {}
    for flex, profile in report.get("vertical", {}).items():
        lift = profile["lift"]["parameter"]
        for mesh in profile["layers"]:
            surface = report["surfaces"][mesh]
            target = surface["vertical"]
            item = (await session.call("workspace_inspect", {"target": target}))[0]
            if not {lift, flex} <= item.get("axes", {}).keys():
                raise ValueError(f"{mesh} 没有同时绑定纵向起落和延迟弯曲")
            default = dict.fromkeys(item["axes"], 0.0)
            rest = await _anchors(session, target, default)
            span = max(float(np.ptp(rest[..., 0])), 1.0e-6)

            def valid(pts, base=rest, width=span):
                dx = np.max(np.abs(pts[..., 0] - base[..., 0]))
                rise = np.diff(pts[..., 1], axis=0)
                return dx <= 0.002 * width and np.all(rise > 0.25 * np.diff(base[..., 1], axis=0))

            changes = []
            start, end = surface["depth"]
            for lead, trail in itertools.product((-1, 0, 1), repeat=2):
                if not lead and not trail:
                    continue
                key = {**default, lift: lead, flex: trail}
                count += 1
                if valid(await _anchors(session, target, key)):
                    continue
                ops = []
                if lead:
                    amount = surface["lift_amount"] / surface["lift_span"]
                    ops.extend(_band(target, lead, start, end, amount, up=True)["operations"])
                if trail:
                    ops.extend(
                        _flex(
                            target, surface["depth"], trail, profile["amount"], profile["curvature"]
                        )["operations"]
                    )
                changes.append({"target": target, "key": key, "operations": ops})
            if not changes:
                continue
            resets = [
                {"op": "reset", "key": c["key"], "target": target, "to": "default"} for c in changes
            ]
            await apply(
                session,
                [
                    {"operation": "keyform_apply", "request": {"changes": resets}},
                    {"operation": "rig_deform", "request": {"changes": changes}},
                ],
                "按原始顺序重建纵向变形器控制点",
            )
            for c in changes:
                if not valid(await _anchors(session, target, c["key"])):
                    raise ValueError(f"{mesh} 纵向控制点发生交叉，需要检查父网格")
            repaired[mesh] = len(changes)
    return {"checked_keys": count, "repaired": repaired}
