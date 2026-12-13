"""Share a paid material checkpoint between the Studio worker and refinement agents."""

import asyncio
import fcntl
from contextlib import asynccontextmanager


@asynccontextmanager
async def locked_artwork(checkpoint):
    lockfile = checkpoint.with_name("." + checkpoint.name + ".prepare.lock")
    with lockfile.open("a") as handle:
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(0.35)
        yield
