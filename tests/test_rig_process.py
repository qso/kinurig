import asyncio
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from kinurig.engine.rigging import psd2live_mcp as rig


def launcher(root, script):
    tool = root / "launcher"
    tool.write_text(f"#!{sys.executable}\n" + script)
    tool.chmod(0o755)
    return SimpleNamespace(psd2live_bin=tool)


@pytest.mark.asyncio
async def test_streams_larger_than_a_pipe_drain_during_an_active_session(monkeypatch, tmp_path):
    tool = launcher(
        tmp_path,
        """
import sys
import time
from pathlib import Path
print('token dummy', flush=True)
print('endpoint http://127.0.0.1:1/mcp', flush=True)
for stream in (sys.stderr.buffer, sys.stdout.buffer):
    stream.write(b'progress ' * 50000)
    stream.flush()
(Path(sys.argv[-1]) / 'completed').write_text('yes')
time.sleep(60)
""",
    )

    @asynccontextmanager
    async def transport(endpoint, http_client):
        yield None, None, None

    class Session:
        async def initialize(self):
            async with asyncio.timeout(5):
                while not (tmp_path / "completed").is_file():
                    await asyncio.sleep(0.01)

    @asynccontextmanager
    async def client(*args, **kwargs):
        yield Session()

    monkeypatch.setattr(rig, "streamable_http_client", transport)
    monkeypatch.setattr(rig, "ClientSession", client)
    async with rig.Psd2LiveMcpSession(tool, tmp_path) as session:
        assert (tmp_path / "completed").read_text() == "yes"
        assert 0 < len(session.stderr_tail) <= 4096
    assert all(r.done() for r in session.readers)
    assert session.proc.returncode is not None


@pytest.mark.asyncio
async def test_failing_handshake_returns_bounded_redacted_stderr(tmp_path):
    tool = launcher(
        tmp_path,
        """
import sys
print('token temporary-handshake-value', flush=True)
print('fatal JVM startup temporary-handshake-value', file=sys.stderr)
sys.exit(11)
""",
    )
    with pytest.raises(RuntimeError, match="fatal JVM startup") as error:
        async with rig.Psd2LiveMcpSession(tool, Path(tmp_path)):
            pytest.fail("broken launcher should fail on entry")
    assert "temporary-handshake-value" not in str(error.value)
