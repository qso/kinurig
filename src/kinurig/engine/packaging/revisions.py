"""Publish a verified revision with one directory exchange, retaining the previous delivery."""

import ctypes
import errno
import os
import platform
from pathlib import Path


def exchange_dirs(current: Path, candidate: Path):
    libc = ctypes.CDLL(None, use_errno=True)
    if platform.system() == "Darwin":
        status = libc.renamex_np(os.fsencode(current), os.fsencode(candidate), 2)
    elif hasattr(libc, "renameat2"):
        status = libc.renameat2(-100, os.fsencode(current), -100, os.fsencode(candidate), 2)
    else:
        raise OSError(errno.ENOTSUP, "此文件系统不支持原子版本替换，候选版本已保留")
    if status:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
