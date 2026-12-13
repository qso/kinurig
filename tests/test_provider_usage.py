import asyncio
import base64
import io
import json

import httpx
import pytest
from PIL import Image

from kinurig.engine.config import NanoBanana3Config
from kinurig.engine.providers import nano_banana3 as provider


def image_block(mode, colour):
    output = io.BytesIO()
    Image.new(mode, (24, 18), colour).save(output, format="PNG")
    return {"type": "image", "data": base64.b64encode(output.getvalue()).decode()}


def reply(blocks, usage):
    return {"steps": [{"type": "model_output", "content": blocks}], "usage": usage}


def use_transport(monkeypatch, handler):
    client = httpx.AsyncClient
    monkeypatch.setattr(
        provider.httpx,
        "AsyncClient",
        lambda **args: client(transport=httpx.MockTransport(handler), **args),
    )


@pytest.mark.asyncio
async def test_optional_flat_pass_and_unknown_usage_survive_retry(monkeypatch, tmp_path):
    seen, sleeps = [], []
    blocks = [image_block("RGB", "white") for _ in range(3)]

    def respond(request):
        seen.append(request)
        if len(seen) == 1:
            return httpx.Response(429, headers={"Retry-After": "14"})
        return httpx.Response(200, json=reply(blocks, {"total_output_tokens": None}))

    async def record_delay(delay):
        sleeps.append(delay)

    use_transport(monkeypatch, respond)
    monkeypatch.setattr(provider.asyncio, "sleep", record_delay)
    work = tmp_path / "generation"
    dest = work / "hair"
    source = tmp_path / "portrait.png"
    Image.new("RGBA", (24, 18)).save(source)
    engine = provider.NanoBanana3Provider(NanoBanana3Config(), "test", usage_dir=work / "usage")
    artifacts = await engine.decompose_layers(
        source,
        ["background", "optional strands", "optional tail"],
        dest,
        "layer",
        optional_indices={1, 2},
    )
    assert len(seen) == 2 and len(sleeps) == 1 and 14 <= sleeps[0] <= 15
    assert seen[0].extensions["timeout"]["connect"] < seen[0].extensions["timeout"]["read"]
    assert seen[0].extensions["timeout"]["read"] >= 300
    for artifact in artifacts[1:]:
        with Image.open(artifact.path) as part:
            assert part.getchannel("A").getextrema() == (0, 0)
    receipt = artifacts[0].cost.model_dump()
    assert receipt["status"] == "accepted" and receipt["usage_known"] is False
    (dest / "usage.json").write_text(json.dumps([receipt]))
    assert provider.collect_generation_costs(work) == [receipt]


@pytest.mark.asyncio
async def test_invalid_paid_batch_keeps_one_receipt_without_installing_images(
    monkeypatch, tmp_path
):
    data = reply(
        [image_block("RGB", "white")] * 3, {"total_output_tokens": None, "output_tokens": 1200}
    )
    use_transport(monkeypatch, lambda request: httpx.Response(200, json=data))
    tmp_pass = tmp_path / "temporary"
    source = tmp_path / "portrait.png"
    Image.new("RGB", (24, 18)).save(source)
    engine = provider.NanoBanana3Provider(NanoBanana3Config(), "test", usage_dir=tmp_path / "usage")
    with pytest.raises(ValueError, match="缺少透明像素"):
        await engine.decompose_layers(
            source, ["bg", "torso", "optional tail"], tmp_pass, "part", optional_indices={2}
        )
    assert not list(tmp_pass.glob("*.png"))
    (cost,) = provider.collect_generation_costs(tmp_path)
    assert cost["status"] == "rejected" and cost["usage_known"] is True
    assert (
        cost["output_images"] == 3
        and cost["output_tokens"] == 1200
        and cost["estimated_usd"] is None
    )


@pytest.mark.asyncio
async def test_ambiguous_read_timeout_is_recorded_and_not_replayed(monkeypatch, tmp_path):
    calls = []

    def dropped(request):
        calls.append(request)
        raise httpx.ReadTimeout("response pending", request=request)

    use_transport(monkeypatch, dropped)
    engine = provider.NanoBanana3Provider(NanoBanana3Config(), "test", usage_dir=tmp_path / "usage")
    with pytest.raises(httpx.ReadTimeout):
        await engine.generate_transparent_character("portrait", tmp_path / "art.png")
    (receipt,) = provider.collect_generation_costs(tmp_path)
    assert len(calls) == 1
    assert receipt["status"] == "usage_unknown" and receipt["usage_known"] is False


@pytest.mark.asyncio
async def test_background_decomposition_resumes_same_remote_handle(monkeypatch, tmp_path):
    calls = []
    interrupted = True

    def respond(request):
        nonlocal interrupted
        calls.append(request.method)
        if request.method == "POST":
            assert json.loads(request.content)["background"] is True
            return httpx.Response(200, json={"id": "image-handle", "status": "in_progress"})
        assert request.url.path.endswith("/image-handle")
        if interrupted:
            interrupted = False
            raise asyncio.CancelledError
        data = reply([image_block("RGB", "white")] * 3, {"output_tokens": 1000})
        return httpx.Response(200, json={**data, "id": "image-handle", "status": "completed"})

    async def advance(_):
        return None

    source = tmp_path / "source.png"
    Image.new("RGBA", (24, 18)).save(source)
    use_transport(monkeypatch, respond)
    monkeypatch.setattr(provider.asyncio, "sleep", advance)

    def decompose():
        engine = provider.NanoBanana3Provider(
            NanoBanana3Config(), "test", usage_dir=tmp_path / "usage"
        )
        return engine.decompose_layers(
            source,
            ["background", "optional ribbons", "optional tail"],
            tmp_path / "parts",
            "layer",
            optional_indices={1, 2},
        )

    with pytest.raises(asyncio.CancelledError):
        await decompose()
    (first,) = provider.collect_generation_costs(tmp_path)
    assert first["status"] == "usage_unknown"
    await decompose()
    (final,) = provider.collect_generation_costs(tmp_path)
    assert final["request_id"] == first["request_id"] and final["status"] == "accepted"
    assert calls == ["POST", "GET", "GET"]
    # Losing local PNGs can trigger a GET-only rebuild after a successful billed request.
    # An interruption of that rebuild must leave the original receipt and amount intact.
    interrupted = True
    with pytest.raises(asyncio.CancelledError):
        await decompose()
    assert provider.collect_generation_costs(tmp_path) == [final]
    assert final["output_tokens"] == 1000 and final["estimated_usd"] is None
    assert calls[-1] == "GET" and calls.count("POST") == 1


@pytest.mark.asyncio
async def test_disconnected_background_submission_cannot_be_billed_again_by_resume(
    monkeypatch, tmp_path
):
    calls = []

    def dropped(request):
        calls.append(request.method)
        raise httpx.ReadTimeout("gateway closed before returning an id", request=request)

    source = tmp_path / "source.png"
    Image.new("RGBA", (24, 18)).save(source)
    use_transport(monkeypatch, dropped)
    engine = provider.NanoBanana3Provider(NanoBanana3Config(), "test", usage_dir=tmp_path / "usage")

    def run():
        return engine.decompose_layers(source, ["bg", "a", "b"], tmp_path / "pass", "layer")

    with pytest.raises(httpx.ReadTimeout):
        await run()
    with pytest.raises(RuntimeError, match="尚无可查询的远端 ID"):
        await run()
    (receipt,) = provider.collect_generation_costs(tmp_path)
    assert len(calls) == 1 and receipt["status"] == "usage_unknown"
