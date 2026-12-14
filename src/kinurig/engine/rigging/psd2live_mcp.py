"""One private headless PSD2Live workspace per build."""

import asyncio
import base64
import json
import re
import tempfile
from contextlib import AsyncExitStack, suppress
from datetime import timedelta
from pathlib import Path

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from .performance import author_performance


class Psd2LiveMcpSession:
    def __init__(self, cfg, store_dir):
        self.cfg = cfg
        self.store_dir = store_dir
        self.stack = AsyncExitStack()
        self.stderr_tail = bytearray()
        self.readers = []
        self.token = ""

    async def _drain(self, stream, *, keep_tail=False):
        while data := await stream.read(32768):
            if keep_tail:
                self.stderr_tail.extend(data)
                del self.stderr_tail[:-4096]

    def _diagnostic(self):
        tail = self.stderr_tail.decode(errors="replace").strip()
        if self.token:
            tail = tail.replace(self.token, "[redacted]")
        tail = re.sub(r"(?i)\b(Bearer|token|api[_-]?key)[\s=:]+\S+", r"\1 [redacted]", tail)
        return tail[-3000:]

    async def __aenter__(self):
        self.proc = await asyncio.create_subprocess_exec(
            str(Path(self.cfg.psd2live_bin).expanduser().resolve()),
            "mcp",
            "--port",
            str(getattr(self.cfg, "mcp_port", 0)),
            "--profile",
            getattr(self.cfg, "mcp_profile", "core"),
            "--store",
            str(self.store_dir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self.readers.append(asyncio.create_task(self._drain(self.proc.stderr, keep_tail=True)))
        try:
            handshake = {}
            async with asyncio.timeout(30):
                while not {"token", "endpoint"} <= handshake.keys():
                    line = await self.proc.stdout.readline()
                    if not line:
                        raise RuntimeError("PSD2Live exited before MCP initialization")
                    key, _, value = line.decode(errors="replace").strip().partition(" ")
                    if key in ("token", "endpoint") and value:
                        handshake[key] = value
                        if key == "token":
                            self.token = value
            self.readers.append(asyncio.create_task(self._drain(self.proc.stdout)))
            client = await self.stack.enter_async_context(
                httpx.AsyncClient(
                    trust_env=False,
                    timeout=180,
                    headers={"Authorization": "Bearer " + handshake["token"]},
                )
            )
            r, w, _ = await self.stack.enter_async_context(
                streamable_http_client(handshake["endpoint"], http_client=client)
            )
            self.session = await self.stack.enter_async_context(
                ClientSession(r, w, read_timeout_seconds=timedelta(seconds=180))
            )
            await self.session.initialize()
            return self
        except BaseException as error:
            if len(self.readers) == 1:
                self.readers.append(asyncio.create_task(self._drain(self.proc.stdout)))
            await self.__aexit__(None, None, None)
            if isinstance(error, Exception) and (detail := self._diagnostic()):
                raise RuntimeError(f"PSD2Live 初始化失败：{detail}") from error
            raise

    async def __aexit__(self, *exc):
        try:
            await self.stack.aclose()
        finally:
            if self.proc.returncode is None:
                with suppress(ProcessLookupError):
                    self.proc.terminate()
                try:
                    await asyncio.wait_for(self.proc.wait(), 8)
                except TimeoutError:
                    with suppress(ProcessLookupError):
                        self.proc.kill()
                    await self.proc.wait()
            # A launcher subprocess can keep inherited pipes open after the JVM exits.
            _, pending = await asyncio.wait(self.readers, timeout=1)
            for task in pending:
                task.cancel()
            await asyncio.gather(*self.readers, return_exceptions=True)

    async def call(self, name, request, **args):
        try:
            result = await self.session.call_tool(name, {"request": request, **args})
        except Exception as error:
            if detail := self._diagnostic():
                raise RuntimeError(f"PSD2Live {name} 通信失败：{detail}") from error
            raise
        reply = result.structuredContent
        if not reply or not reply.get("ok"):
            raise RuntimeError(
                f"PSD2Live {name}: {reply.get('error') if reply else str(result.content)[:400]}"
            )
        return reply["data"], result.content

    async def write(self, name, request, **args):
        info, _ = await self.call("workspace_inspect", {"scope": "project"})
        data, _ = await self.call(name, dict(request, state=info["state"]), **args)
        async with asyncio.timeout(240):
            while data.get("terminal") is False:
                data, _ = await self.call("job", {"id": data["id"], "timeout_ms": 30000}, op="wait")
        if data.get("status", "completed") != "completed":
            error = data.get("error") or data.get("message")
            if isinstance(error, dict) and isinstance(error.get("diagnostics"), dict):
                # A failed full geometry scan can contain tens of MB of
                # healthy poses. Keep the offending coordinates and counts.
                diagnostic = error["diagnostics"]
                error = {
                    **error,
                    "diagnostics": {
                        **{k: v for k, v in diagnostic.items() if k.endswith("Count")},
                        "violations": (diagnostic.get("violations") or [])[:8],
                    },
                }
            raise RuntimeError(f"PSD2Live {name}: {error}")
        return data.get("result", data)

    async def import_layout_and_rig(
        self,
        layout_manifest_path,
        out_project_path,
        poses_grid_path,
        *,
        motion_profile="lively",
        face_scale=1.0,
    ):
        layout = json.loads(layout_manifest_path.read_text())
        from ..artprep.underpaint_seal import prepare_compiler_layers
        from .face_volume import place_ear_accessories_behind_face
        from .pose_packs import bind_pose_packs, validate_pose_materials

        validate_pose_materials(layout_manifest_path.parent, layout["layers"])
        # 3.9.1 can materialize a hidden reference as an ArtMesh in runtime exports.
        # Keep references in the artist's Layout and remove them at the compiler boundary.
        layout["layers"] = [layer for layer in layout["layers"] if not layer.get("reference")]
        layout["layers"] = place_ear_accessories_behind_face(layout["layers"])
        used = {layer.get("id") for layer in layout["layers"]}
        for n, layer in enumerate(layout["layers"]):
            if not layer.get("id"):
                key = f"Layer{n + 1}"
                while key in used:
                    key += "_"
                layer["id"] = key
                used.add(key)
        # The compiler may seal an underdrawing in a temporary file. The
        # planner must see the artist's original gaps, even after cleanup.
        source_layers = {row["id"]: row for row in layout["layers"]}
        from . import body_surface

        originals = list(source_layers.values())
        anatomy = body_surface.articulation(originals, layout_manifest_path.parent)
        with tempfile.TemporaryDirectory(
            prefix=".sealed-", dir=layout_manifest_path.parent
        ) as sealed_tmp:
            sealed_dir = Path(sealed_tmp)
            layout["layers"], seal_report = prepare_compiler_layers(
                layout["layers"], layout_manifest_path.parent, sealed_dir
            )
            if anatomy.get("arms"):
                seal_report["compiler_arm_names"] = body_surface.compiler_arm_names(
                    layout["layers"], anatomy
                )
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", dir=layout_manifest_path.parent
            ) as source:
                # A cuff surrounding a measured arm must share that arm's turn
                # transform. Only the compiler copy needs the arm role. Keep
                # the material and painter-facing sleeve tags throughout planning.
                from .cuff import assembly

                cuffs = assembly(originals) if anatomy.get("arms") else {}
                rows = [
                    {**row, "tags": ["arm", cuffs[row["id"]]["side"]]}
                    if row["id"] in cuffs and cuffs[row["id"]]["side"] in anatomy["arms"]
                    else row
                    for row in layout["layers"]
                ]
                json.dump({**layout, "layers": rows}, source)
                source.flush()
                await self.write(
                    "project", {"path": str(Path(source.name).resolve())}, op="import_layout"
                )
        info, _ = await self.call("workspace_inspect", {"scope": "layers"})
        while len(info["items"]) < info["total"]:
            page, _ = await self.call(
                "workspace_inspect", {"scope": "layers", "offset": len(info["items"])}
            )
            if not page["items"]:
                raise ValueError("未取得完整图层列表")
            info["items"].extend(page["items"])
        for expected, actual in zip(layout["layers"], info["items"], strict=True):
            if expected.get("reference"):
                continue
            sides = set(expected.get("tags", [])) & {"left", "right"}
            if actual["role"] == "unknown" or sides and actual["side"] not in sides:
                raise ValueError(f"请复核图层 {expected['name']} 的语义和侧别")
        strips = {}
        planning = None
        if motion_profile == "dancer":
            from .flow_mesh import prepare_outlines

            planning = await prepare_outlines(
                self, layout, info["items"], layout_manifest_path.parent, source_layers
            )
            from .contour import prepare_contours

            contours = await prepare_contours(
                self,
                source_layers,
                planning,
                body_surface.regions(originals, anatomy),
                layout_manifest_path.parent,
            )
            strips = {k: g for k, g in planning[1].items() if g.get("role") == "ribbon"}
        await self.write(
            "workspace_call", {"preset_group": "modern-full"}, operation="rig_generate"
        )
        measured = {}
        if motion_profile == "dancer" or anatomy:
            from . import rest_space
            from .part_controls import _base_meshes

            models = await _base_meshes(self)
            for side, arm in anatomy.get("arms", {}).items():
                parents = {models[key]["parentId"] for key in arm["layers"]}
                if len(parents) != 1:
                    raise ValueError(f"{side} 臂各段在骨骼绑定前必须共用身体变形器")
            group = body_surface.regions(originals, anatomy)
            coordinates = await rest_space.sample_rest(
                self, [models[k]["target"][5:] for k in group]
            )
            measured = await body_surface.add_anatomy_points(
                self, originals, anatomy, models, coordinates, layout_manifest_path.parent
            )
        parts, features, motion = await author_performance(
            self,
            layout,
            info["items"],
            motion_profile,
            face_scale,
            layout_manifest_path.parent,
            strips=strips,
            anatomy=anatomy,
            measured=measured,
            planning=planning,
            skin_checkpoint=Path(out_project_path).with_name("skin.psd2live"),
        )
        features["underpaint_seal"] = seal_report
        features["pose_packs"] = await bind_pose_packs(
            self, layout_manifest_path.parent, layout["layers"]
        )
        if motion_profile == "dancer":
            from .flow_mesh import bind_flow_mesh
            from .hanging import bind_hanging
            from .performance import _items
            from .vertical_motion import audit_vertical

            features["contour_sampling"] = contours
            follow = features.get("material_motion", {}).get("follow_through", {})
            if follow.get("vertical"):
                # Catch bad composed rows while their source is still
                # accessible. A later axis can revalidate the entire rig
                # before we get to the final verification.
                follow["grid_initial"] = await audit_vertical(self, follow)
            await bind_flow_mesh(
                self, list(source_layers.values()), features, layout_manifest_path.parent, planning
            )
            await bind_hanging(self, layout["layers"], parts, features, layout_manifest_path)
            if follow.get("vertical"):
                follow["grid_review"] = await audit_vertical(self, follow)
            # Source mesh overrides are written after the import inventory.
            # Keep the delivered layer report in sync with the edited project.
            info["items"] = await _items(self, "layers")
            info["total"] = len(info["items"])
        from . import acting_face, acting_motion, eyelid_fit
        from .performance import _items

        params = {p["id"]: p for p in await _items(self, "parameters")}
        features["acting"] = await acting_face.bind(
            self, originals, layout_manifest_path.parent, params
        )
        # All motion profiles blink. The fitter checks the actual eye axes,
        # preserves the open drawing and rehearses edits on a disposable rig.
        features["acting"]["blink"] = await eyelid_fit.fit(self, originals, params)
        if motion_profile == "dancer":
            from . import ear_attachments

            materials = features["material_motion"]
            attached = await ear_attachments.bind(self, originals, parts, materials, params)
            if attached:
                follow = materials["follow_through"]
                follow["ear_hooks"] = {k: v for k, v in attached.items() if "ear" not in v}
                follow["ear_wings"] = {k: v for k, v in attached.items() if "ear" in v}
        features["acting"]["motions"] = await acting_motion.install(
            self, params, features, motion_profile
        )
        neck = features.get("material_motion", {}).get("neck")
        if neck and neck.get("layer") in source_layers:
            from . import neck_follow

            await neck_follow.complete(
                self, neck, source_layers[neck["layer"]], layout_manifest_path.parent
            )
        from . import temple_support

        if motion_profile == "dancer":
            from . import strand_projection

            features["strand_projection"] = await strand_projection.fit(self, originals)
        # A close-fitting back plate can support a short bob or a pair of
        # braids, even if the rig has no long-hair inertia controls.
        motion_data = features["material_motion"]
        follow = motion_data.get("follow_through", {})
        temples = await temple_support.fit(self, originals, follow, layout_manifest_path.parent)
        if follow or temples.get("plate"):
            motion_data.setdefault("follow_through", {})["temples"] = temples
        info.update(part_controls=parts, rig_features=features, motion=motion)
        await self.write("project", {"path": str(out_project_path.resolve())}, op="save_as")
        await self.render_pose_sheets(layout["canvas"], info["items"], poses_grid_path)
        return info

    async def render_pose_sheets(self, canvas, layers, poses_grid_path):
        poses = [
            {"ParamAngleX": x, **change}
            for change in ({}, {"ParamEyeLOpen": 0, "ParamEyeROpen": 0}, {"ParamMouthOpenY": 1})
            for x in (-30, 0, 30)
        ]
        diagonal = [
            {"ParamAngleX": x, "ParamAngleY": y} for y in (10, 0, -10) for x in (-15, 0, 15)
        ]
        frame = {"mode": "canvas_rect", "top": 0, "left": 0, **canvas}
        sheets = [
            (poses_grid_path, poses, frame),
            (poses_grid_path.with_name("diagonal.png"), diagonal, frame),
        ]
        eye_bounds = [i["bounds"] for i in layers if i["role"] == "eyewhite"]
        if eye_bounds:
            left = min(b[0] for b in eye_bounds)
            right = max(b[2] for b in eye_bounds)
            middle_y = (min(b[1] for b in eye_bounds) + max(b[3] for b in eye_bounds)) / 2
            span = max(1, right - left)
            closeup = {
                "mode": "canvas_rect",
                "left": left - 0.32 * span,
                "top": middle_y - 0.37 * span,
                "width": 1.64 * span,
                "height": 0.74 * span,
            }
            combinations = [
                {
                    "ParamAngleX": yaw,
                    "ParamAngleY": pitch,
                    "ParamEyeBallX": gaze,
                    "ParamEyeBallY": eye_y,
                    "ParamEyeLOpen": opening,
                    "ParamEyeROpen": opening,
                }
                for opening in (1, 0.5, 0)
                for yaw, pitch, gaze, eye_y in [
                    (-18, -10, -0.96, -0.85),
                    (0, 0, 0, 0),
                    (18, 8, 0.96, 0.62),
                ]
            ]
            sheets.append((poses_grid_path.with_name("eyes.png"), combinations, closeup))
        for sheet, positions, viewport in sheets:
            _, content = await self.call(
                "view",
                {
                    "viewport": viewport,
                    "columns": 3,
                    "poses": positions,
                    "target_long_edge": 1440,
                },
                op="render_poses",
            )
            data = next((c.data for c in content if c.type == "image"), None)
            if not data:
                raise RuntimeError("PSD2Live returned no pose sheet")
            sheet.write_bytes(base64.b64decode(data, validate=True))
