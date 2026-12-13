"""Apply the same exported pendulum limits as VTS to the default MIT web player.

P2LRT v2 STRS / PHYS records are specified in docs/zh/spec/P2LRT_V2.md
of the external compiler. The optional live SIMS solver is independent.
"""

import struct
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory

from ..rigging.physics_polish import simulation_limits
from .simulation_budget import _TOC, _Reader


def polish_wallpaper_physics(model: Path):
    # Only the compiler's default uncompressed v2 output is edited. Do not
    # guess at newer record layouts or rewrite other chunks.
    if not model.is_file():
        return None
    with model.open("rb") as src:
        header = src.read(32)
        if len(header) != 32 or not header.startswith(b"P2LRT\0\0\0\x02\0"):
            return None
        count, table = struct.unpack_from("<II", header, 16)
        if count > 4096 or table != 32:
            raise ValueError("Unexpected P2LRT chunk table")
        entries = {}
        for n in range(count):
            tag, version, flags, offset, size, raw, checksum, _ = _TOC.unpack(src.read(40))
            if tag not in (b"STRS", b"PHYS"):
                continue
            if version not in ({1, 2} if tag == b"PHYS" else {1}) or flags & 12:
                return {"status": "unsupported_layout"}
            if size != raw or size > 64 * 1024**2 or offset < table + count * 40:
                raise ValueError("Invalid physics metadata")
            entries[tag] = (n, offset, size, checksum, flags)
        if len(entries) != 2:
            return None

        def chunk(tag):
            _, start, length, crc, flags = entries[tag]
            src.seek(start)
            data = src.read(length)
            if len(data) != length or flags & 2 and zlib.crc32(data) != crc:
                raise ValueError("Invalid physics metadata CRC")
            return data

        strings = chunk(b"STRS")
        original = chunk(b"PHYS")
    size = struct.unpack_from("<I", strings)[0]

    def name(i):
        if i >= size:
            return ""
        start, end = struct.unpack_from("<II", strings, 4 + 4 * i)
        base = 8 + 4 * size
        return strings[base + start : base + end].decode()

    data = bytearray(original)
    reader = _Reader(data)
    reader.skip(4)
    adjusted = 0

    def constrain(field):
        pos = reader.pos
        reader.skip(4)
        if limits:
            val = struct.unpack_from("<f", data, pos)[0]
            struct.pack_into("<f", data, pos, limits(field, val))

    for _ in range(reader.u32()):
        gid = name(reader.u32())
        reader.skip(4)
        limits = simulation_limits(gid)
        adjusted += int(bool(limits))
        reader.skip(reader.u32() * 10)
        for _ in range(reader.u32()):
            reader.skip(8)
            constrain("Scale")
            reader.skip(6)
        for _ in range(reader.u32()):
            reader.skip(4)
            for field in ("Mobility", "Delay", "Acceleration"):
                constrain(field)
        reader.skip(24)
    if reader.pos != len(data):
        raise ValueError("Unexpected PHYS data layout")
    if original != data:
        n, offset, _, _, flags = entries[b"PHYS"]
        with TemporaryDirectory(dir=model.parent) as tmp:
            result = Path(tmp) / model.name
            import shutil

            shutil.copyfile(model, result)
            with result.open("r+b") as dst:
                dst.seek(offset)
                dst.write(data)
                if flags & 2:
                    dst.seek(table + n * _TOC.size + 32)
                    dst.write(struct.pack("<I", zlib.crc32(data)))
            result.replace(model)
    return {"status": "calibrated", "groups": adjusted, "crc32": zlib.crc32(data)}
