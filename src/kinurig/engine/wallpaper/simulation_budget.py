"""Budget live XPBD work in a Web export, retaining the original art meshes and collisions.

The editor's substep count is stored in the public P2LRT v2 SIMS chunk, independently
of both the render meshes and the Cubism bake. The field layout is documented at
https://github.com/tsunehimatoi/psd2live/blob/f4aa42b50410b4cbfdc87729c111cf15c03b5a82/docs/en/spec/P2LRT_V2.md
"""

import shutil
import struct
import subprocess
import zlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

_TOC = struct.Struct("<4sHHQQQII")
# Calibrated against an actual 60 Hz browser. Bending a pair of triangles takes
# substantially more work than projecting one distance or area constraint.
_WORK_PER_FRAME = 660_000
_ARRAY_WIDTH = {0: 4, 1: 2, 2: 2, 16: 2, 17: 4, 32: 1}


class _Reader:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def skip(self, count):
        self.pos += count
        if self.pos > len(self.data):
            raise ValueError("P2LRT simulation exceeds its declared chunk")

    def u32(self):
        value = struct.unpack_from("<I", self.data, self.pos)[0]
        self.skip(4)
        return value

    def refs(self):
        self.skip(self.u32() * 4)

    def array(self):
        self.skip((-self.pos) % 4)
        codec = self.data[self.pos]
        self.skip(4)
        count = self.u32()
        self.skip(count * _ARRAY_WIDTH[codec])
        return count


@dataclass
class _Scene:
    id_ref: int
    rate: float
    step_offset: int
    requested: int
    mesh_indices: list[int]
    particles: int
    work: float
    steps: int


def _scenes(data):
    r = _Reader(data)
    r.skip(4)  # Extension feature and hook mask.
    for _ in range(3):
        r.refs()
    for _ in range(r.u32()):
        r.u32()
        r.refs()
        r.refs()
    r.refs()
    scenes = []
    for _ in range(r.u32()):
        ref = r.u32()
        rate = struct.unpack_from("<f", data, r.pos)[0]
        r.skip(4)
        offset = r.pos
        steps = r.u32()
        r.skip(20)  # Gravity, wind, and pin compliance.
        meshes = r.u32()
        indices = []
        particles = 0
        for _ in range(meshes):
            indices.append(r.u32())
            particles += r.u32()
        # Arrays follow the exact SIMS v1 field order. Positions, pins, constraint
        # values, anchors, and collider indices all remain byte-for-byte intact.
        counts = [r.array() for _ in range(29)]
        edges, triangles, bends, welds, tethers = (counts[i] for i in (9, 14, 18, 21, 26))
        work = (particles + edges + triangles + 4 * bends + 2 * welds + tethers) * rate / 60
        r.refs()
        r.refs()
        for _ in range(r.u32()):
            r.u32()
            keys = r.array()
            for _ in range(r.u32()):
                r.u32()
                for _ in range(keys):
                    r.array()
        r.refs()
        scenes.append(_Scene(ref, rate, offset, steps, indices, particles, work, steps))
    if r.pos != len(data):
        raise ValueError("Unexpected trailing P2LRT simulation fields")
    return scenes


def _assign_steps(scenes):
    # Small scenes keep their authoring rate. Share remaining time among the
    # expensive scenes so one fine hair mesh cannot starve a separate drape.
    remaining = float(_WORK_PER_FRAME)
    ordered = sorted(scenes, key=lambda s: s.work * s.requested)
    for index, scene in enumerate(ordered):
        share = remaining / (len(ordered) - index)
        if scene.work > 0:
            scene.steps = max(1, min(scene.requested, round(share / scene.work)))
        remaining -= scene.steps * scene.work


def _decompress(data, codec):
    if codec == 0:
        return data
    if codec == 1:
        return zlib.decompress(data)
    if codec == 2:
        try:
            from compression import zstd
        except ImportError:
            # Python 3.12 and 3.13 can also consume zstd exports with its CLI.
            command = shutil.which("zstd")
            if not command:
                return None
            return subprocess.run(
                [command, "-dq", "-c"], input=data, capture_output=True, check=True
            ).stdout
        return zstd.decompress(data)
    return None


def budget_web_simulation(model, previous=None, *, restore_compiler=False):
    """Apply only to a recognized Web simulation, atomically and idempotently."""
    model = Path(model)
    if not model.is_file():
        return None
    with model.open("rb") as src:
        header = src.read(32)
        if len(header) < 32 or header[:8] != b"P2LRT\0\0\0" or header[8:10] != b"\x02\0":
            return None
        count, toc = struct.unpack_from("<II", header, 16)
        src.seek(toc)
        entries = list(_TOC.iter_unpack(src.read(count * _TOC.size)))
        index = next((i for i, e in enumerate(entries) if e[:2] == (b"SIMS", 1)), None)
        if index is None:
            return None
        _, _, flags, start, length, raw_size, crc, _ = entries[index]
        src.seek(start)
        stored = src.read(length)
        actual = zlib.crc32(stored)
        if len(stored) != length or (flags & 2 and actual != crc):
            raise ValueError("Invalid P2LRT simulation size or CRC")
        same_chunk = previous and previous.get("crc32") == actual
        if restore_compiler and not same_chunk:
            raise ValueError("Simulation budget does not match the runtime under review")
        if not restore_compiler and same_chunk and previous.get("workBudget") == _WORK_PER_FRAME:
            return previous
        codec = (flags >> 2) & 3
        raw = _decompress(stored, codec)
        if raw is None:
            return {"status": "original_compression", "codec": codec}
        if len(raw) != raw_size:
            raise ValueError("Invalid unpacked P2LRT simulation size")
        raw = bytearray(raw)
        compiler_crc = zlib.crc32(raw)
        scenes = _scenes(raw)
        if restore_compiler:
            authoring = {s["idRef"]: s["compilerSubsteps"] for s in previous["scenes"]}
            for scene in scenes:
                scene.steps = int(authoring[scene.id_ref])
                if not 1 <= scene.steps <= 128:
                    raise ValueError("Saved compiler substep count is outside the P2LRT range")
        else:
            _assign_steps(scenes)
        changed = any(s.steps != s.requested for s in scenes)
        if changed:
            for scene in scenes:
                struct.pack_into("<I", raw, scene.step_offset, scene.steps)
            if (
                restore_compiler
                and "compilerRawCrc32" in previous
                and zlib.crc32(raw) != previous["compilerRawCrc32"]
            ):
                raise ValueError("The restored simulation differs from the compiler export")
            # When replacing a compressed chunk, deflate is a portable native
            # P2LRT codec. Other chunks are copied exactly, including their CRCs.
            updated = zlib.compress(raw) if codec else raw
            actual = zlib.crc32(updated)
            with TemporaryDirectory(prefix=".simulation-", dir=model.parent) as staging:
                result = Path(staging) / model.name
                with result.open("w+b") as dst:
                    src.seek(0)
                    dst.write(src.read(toc + len(entries) * _TOC.size))
                    for i in sorted(range(len(entries)), key=lambda i: entries[i][3]):
                        tag, version, fl, old, size, expanded, chk, reserved = entries[i]
                        dst.write(bytes((-dst.tell()) % 16))
                        new = dst.tell()
                        if i == index:
                            fl = (fl & ~12) | (4 if codec else 0)
                            size, chk = len(updated), actual if fl & 2 else 0
                            dst.write(updated)
                        else:
                            src.seek(old)
                            remaining = size
                            while remaining:
                                block = src.read(min(remaining, 1024 * 1024))
                                if not block:
                                    raise ValueError("Incomplete P2LRT chunk")
                                dst.write(block)
                                remaining -= len(block)
                        entries[i] = tag, version, fl, new, size, expanded, chk, reserved
                    dst.seek(toc)
                    for entry in entries:
                        dst.write(_TOC.pack(*entry))
                shutil.copymode(model, result)
                src.close()  # Windows cannot replace an open input file.
                result.replace(model)
    return {
        "status": "restored" if restore_compiler else "budgeted" if changed else "original",
        "workBudget": _WORK_PER_FRAME,
        "compilerRawCrc32": previous.get("compilerRawCrc32") if restore_compiler else compiler_crc,
        "crc32": actual,
        "scenes": [
            {
                "idRef": s.id_ref,
                "hz": s.rate,
                "meshes": len(s.mesh_indices),
                "meshIndices": s.mesh_indices,
                "particles": s.particles,
                "compilerSubsteps": s.requested,
                "runtimeSubsteps": s.steps,
            }
            for s in scenes
        ],
    }
