"""Read only model assets from local ZIP/RAR packages using the system's libarchive."""

import json
import shutil
import subprocess
import tarfile
from pathlib import PurePosixPath

ALLOWED = (
    ".model3.json",
    ".vtube.json",
    ".physics3.json",
    ".cdi3.json",
    ".exp3.json",
    ".motion3.json",
    ".pose3.json",
    ".moc3",
    ".png",
)


def unpack_native(archive, folder, entry=None):
    exe = shutil.which("bsdtar")
    if not exe:
        raise ValueError("读取 ZIP/RAR 需要 bsdtar，也可直接选择已解压的 .model3.json")
    # Convert to a sequential tar stream. Never give an archive control over filesystem operations.
    command = [exe, "-cf", "-", "--format", "pax", "@" + str(archive.resolve())]
    used = 0
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as members:
                for count, member in enumerate(members):
                    if count > 12_000:
                        raise ValueError("模型归档条目过多")
                    if not member.isfile() or not member.name.lower().endswith(ALLOWED):
                        continue
                    name = PurePosixPath(member.name)
                    if name.is_absolute() or any(
                        s.startswith(".") or ":" in s or "\\" in s for s in name.parts
                    ):
                        continue
                    if member.size > 512 * 1024**2 or used + member.size > 2 * 1024**3:
                        raise ValueError("模型资源超过本机单次导入容量")
                    target = folder.joinpath(*name.parts)
                    target.parent.mkdir(exist_ok=True, parents=True)
                    with members.extractfile(member) as stream, target.open("xb") as out:
                        copied = 0
                        while chunk := stream.read(256 * 1024):
                            copied += len(chunk)
                            used += len(chunk)
                            if copied > member.size or used > 2 * 1024**3:
                                raise ValueError("模型资源超过申明大小")
                            out.write(chunk)
                        if copied != member.size:
                            raise ValueError("模型归档中的资源不完整")
            if proc.wait():
                raise ValueError("无法读取完整的模型归档")
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.kill()
    if entry:
        chosen = (folder / entry).resolve()
        if (
            chosen.is_relative_to(folder.resolve())
            and chosen.is_file()
            and chosen.name.lower().endswith(".model3.json")
        ):
            return chosen
        raise ValueError("归档中没有指定的 .model3.json")
    candidates = []
    for item in sorted(folder.rglob("*.model3.json")):
        try:
            refs = json.loads(item.read_text(encoding="utf-8-sig"))["FileReferences"]
            required = [refs["Moc"], *refs["Textures"]]
            if all(
                isinstance(name, str)
                and (item.parent / name).resolve().is_relative_to(item.parent.resolve())
                and (item.parent / name).is_file()
                for name in required
            ):
                candidates.append(item)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    if len(candidates) != 1:
        listing = ", ".join(str(p.relative_to(folder)) for p in candidates[:15])
        raise ValueError("请选择完整模型的 --entry 路径：" + (listing or "归档缺少 MOC3 或贴图"))
    return candidates[0]
