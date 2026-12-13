"""Author secondary motion on the existing, independently deformable hair and accessories."""


def _pendulum(group, count, name, body_inputs):
    """Keep the physical length; place each skin control on its corresponding new node."""
    previous = group["segments"]
    count = max(count, len(previous))
    span = sum(segment["length"] for segment in previous)
    # Distribute physical nodes along arc length, including non-uniform authored chains.
    edges = []
    end = 0.0
    for segment in previous:
        end += segment["length"]
        edges.append(end / span)
    segments = []
    j = 0
    for i in range(count):
        while j + 1 < len(previous) and edges[j] < (i + 0.5) / count:
            j += 1
        segments.append({**previous[j], "length": span / count})
    outputs = [
        {
            **output,
            "vertex": min(count, max(1, round(edges[output["vertex"] - 1] * count))),
        }
        for output in group["outputs"]
    ]
    # Expression inputs are added later by their own modifier. Referencing those
    # parameters from an earlier stack entry would make the source order-dependent.
    inputs = [item for item in group["inputs"] if not item["parameter"].startswith("ParamExpr")]
    used = {item["parameter"] for item in inputs}
    inputs.extend(item for item in body_inputs if item["parameter"] not in used)
    return {
        "id": name,
        "name": group["name"],
        "inputs": inputs,
        "outputs": outputs,
        "segments": segments,
        "normalization": group["normalization"],
    }


async def author_draped_physics(session, parts, *, strips=None):
    observation, _ = await session.call("workspace_inspect", {"scope": "physics"})
    native = {group["id"]: group for group in observation["groups"] if group["active"]}
    stack, _ = await session.call("modifier", {}, op="stack")
    by_mesh = {part["mesh"]: part for part in parts}
    body_inputs = []
    for axis, kind, weight in (("ParamBodyAngleY", "angle", 18.0), ("ParamBreath", "x", 7.0)):
        page, _ = await session.call("workspace_inspect", {"scope": "parameters", "query": axis})
        if any(item["id"] == axis for item in page["items"]):
            body_inputs.append({"parameter": axis, "type": kind, "weight": weight})
    for source in stack["entries"]:
        if not source["effective_enabled"]:
            continue
        owned = [
            entry
            for entry in source["contributions"]
            if entry["kind"] == "physics" and entry["change"] == "added" and entry["id"] in native
        ]
        if not owned:
            continue
        config = source["config"]
        kind = source["type"]
        if kind in {"hair/chains", "outfit.ribbons", "outfit.skirt"}:
            edits = {}
            for entry in owned:
                if slot := entry.get("physics_slot"):
                    # Short bangs respond sooner than the shoulder-length drapery.
                    count = 5 if slot.startswith("chain:Front:") else 6
                    edits[slot] = _pendulum(native[entry["id"]], count, slot, body_inputs)
                    if kind == "outfit.ribbons" and any(
                        f":{key}:" in slot for key in (strips or ())
                    ):
                        # One chain drives the continuous curve. The default
                        # per-piece pitch springs would pull the joins apart.
                        for output in edits[slot]["outputs"]:
                            output["scale"] = 0.0
            if edits:
                config.setdefault("physics", {}).update(edits)
                await session.write(
                    "modifier", {"id": source["id"], "type": kind, "config": config}, op="update"
                )
        elif kind == "swing" and len(config["targets"]) == 1:
            owner = by_mesh.get(config["targets"][0])
            if not owner:
                continue
            # Cubism allows up to three axes per warp. Separate the physical chain
            # from that limit, while the original root/middle/tip keys drive the artwork.
            for motion in config["motions"]:
                motion["physics"] = None
            await session.write(
                "modifier", {"id": source["id"], "type": kind, "config": config}, op="update"
            )
            count = {"long": 6, "rear": 6, "ribbon": 6, "scalp": 3}.get(owner["profile"], 4)
            for i, entry in enumerate(owned):
                spec = _pendulum(native[entry["id"]], count, f"Wave{source['id']}{i}", body_inputs)
                await session.write(
                    "modifier",
                    {"type": "physics", "targets": source["targets"], "config": spec},
                    op="add",
                )
