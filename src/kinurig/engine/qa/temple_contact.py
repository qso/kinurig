"""Measure backing room and contact with a pair of native head-turn replays."""

from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from playwright.sync_api import Error as PlayerError
from playwright.sync_api import sync_playwright

from ..config import PipelineConfig
from ..cubism_view.importer import import_model
from ..pipeline import TARGETS
from .turn_review import _alpha, capture_temples


@dataclass
class Contact:
    """Keep only comparable sample coordinates, opacity edges and free space."""

    timing: list = field(default_factory=list)
    sizes: list = field(default_factory=list)
    outlines: list = field(default_factory=list)
    room: dict = field(default_factory=dict)
    scale: float = float("inf")

    def record(self, pose, portrait):
        mask = _alpha(portrait) >= 160
        height, width = mask.shape
        # Distance from the left and right borders, including blank rows.
        edge = np.stack([mask.argmax(1), mask[:, ::-1].argmax(1)])
        edge[:, ~mask.any(1)] = width
        self.outlines.append(edge)
        if "plate" not in pose:
            return
        xy = np.asarray(pose["plate"], float).reshape(-1, 2)
        scale = pose["scale"]
        if not np.isfinite(xy).all() or not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid native projection")
        self.scale = min(self.scale, scale)
        positive = pose["x"] > 0
        column = xy[:, 0] if positive else width - xy[:, 0]
        y = np.rint(xy[:, 1]).astype(int)
        # Stay behind the narrowest of the nearby rows, even while a
        # moving lock crosses the cheek. Convert screen px to model px.
        offsets = np.clip(y[:, None] + np.arange(-2, 3), 0, height - 1)
        available = width - edge[int(positive), offsets].max(1) - column
        key = (1 if positive else -1, pose["y"])
        limit = np.maximum(0, available / scale)
        self.room[key] = np.minimum(limit, self.room.get(key, limit))


def observe_contact(moc, plate=None):
    """Each replay starts with a fresh player and the same 60 Hz input history."""
    with TemporaryDirectory() as folder, sync_playwright() as pw:
        cfg = PipelineConfig()
        cfg.project.outputs_dir = str(Path(folder).resolve())
        view = import_model(cfg, moc.parent, "trial", texture_limit=4096) / TARGETS["web"]
        contact = Contact()
        args = ["--enable-unsafe-swiftshader"]
        try:
            browser = pw.chromium.launch(channel="chrome", args=args)
        except PlayerError:
            browser = pw.chromium.launch(args=args)
        try:
            report = capture_temples(browser, view, plate=plate, observe=contact.record)
        finally:
            browser.close()
    if report["status"] != "measured" or len(contact.outlines) != 78:
        raise ValueError("Incomplete native temple replay")
    for row in report["frames"]:
        contact.timing.append((row["turn"], row["frame"], row["actual"]))
        contact.sizes.append(row["temple_gap_px"])
    return contact


def compare_contact(before, after):
    old, new = np.asarray(before.outlines), np.asarray(after.outlines)
    if before.timing != after.timing or old.shape != new.shape:
        raise ValueError("Different timing or framing in temple replay")
    initial, final = np.asarray(before.sizes), np.asarray(after.sizes)
    outward = int(np.max(old - new, initial=0))
    # Reject expanded silhouettes, new gaps and trades between sides. Allow
    # two pixels at the outer edge for texture filtering in the 768 x 660 view.
    improved = (
        initial.max() >= 18
        and final.max() < initial.max()
        and final.sum() <= 0.5 * initial.sum()
        and np.all(final <= initial + 2)
        and not np.any((initial == 0) & (final > 0))
    )
    return {
        "accepted": bool(improved and outward <= 2),
        "gap_improved": bool(improved),
        "samples": len(initial),
        "outward_px": outward,
        "before_peak_px2": int(initial.max()),
        "after_peak_px2": int(final.max()),
        "before_affected": int(np.count_nonzero(initial)),
        "after_affected": int(np.count_nonzero(final)),
        "before_sum_px2": int(initial.sum()),
        "after_sum_px2": int(final.sum()),
    }
