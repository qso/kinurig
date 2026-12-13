"""Map the editor's per-warp coordinates into the neutral canvas of the exported rig."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..qa.native_solver import sample_native
from .psd2live_cli import Psd2LiveCli


async def sample_rest(session, meshes):
    """Use the external compiler's actual mesh bounds, including margin and trim.

    A source rectangle encloses painted pixels. It need not enclose the
    compiled contour and cannot be substituted for its extent at a seam.
    """
    if not meshes:
        return {}
    with TemporaryDirectory(prefix="rest-coordinates-") as tmp:
        project = Path(tmp) / "rest.psd2live"
        web = Path(tmp) / "web"
        web.mkdir()
        await session.write("project", {"path": str(project)}, op="save_as")
        await asyncio.to_thread(Psd2LiveCli(session.cfg).export_target, project, "web", web)
        data = await asyncio.to_thread(
            sample_native,
            web,
            Path(__file__).with_name("attachment_samples.cjs"),
            args=(json.dumps({"meshes": sorted(set(meshes)), "poses": []}),),
        )
        return {k: np.asarray(v, float).reshape(-1, 2) for k, v in data["frames"][0].items()}
