"""Gemini Interactions image generation with bounded retries and explicit per-call usage."""

import asyncio
import base64
import hashlib
import io
import json
import os
import random
import tempfile
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

import httpx
from PIL import Image, ImageOps

from ..config import resolve_gemini_api_key
from ..models.schemas import ArtifactCost
from .base import ImageArtifact, write_receipt

RATIOS = ("1:1", "3:4", "4:3", "2:3", "3:2", "9:16", "16:9", "4:5", "5:4")


def collect_generation_costs(work: Path) -> list[dict]:
    """Combine committed pass records and even rejected responses from the API."""
    costs = []
    seen = set()
    for path in sorted((work / "usage").glob("*.json")):
        record = json.loads(path.read_text())
        seen.add(record["request_id"])
        costs.append(record)
    for checkpoint in sorted(work.glob("*/usage.json")):
        costs.extend(
            c for c in json.loads(checkpoint.read_text()) if c.get("request_id") not in seen
        )
    return costs


def _retry_delay(attempt: int, retry_after: str | None) -> float:
    delay = 2 ** (attempt + 1)
    if retry_after:
        try:
            minimum = float(retry_after)
        except ValueError:
            try:
                minimum = (parsedate_to_datetime(retry_after) - datetime.now(UTC)).total_seconds()
            except (ValueError, TypeError, OverflowError):
                minimum = 0
        delay = max(delay, minimum)
    return delay + random.uniform(0, 1)


def _save_request(path, record, *, reserve=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        json.dump(record, file)
    tmp = Path(file.name)
    try:
        if reserve:
            os.link(tmp, path)
        else:
            tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


async def _poll_interaction(client, url, headers, deadline):
    """GET can be retried after a disconnected read without starting a second billed run."""
    delay = 2
    while time.monotonic() + delay < deadline:
        await asyncio.sleep(delay)
        try:
            result = await client.get(url, headers=headers)
        except httpx.TransportError:
            delay = min(delay + 2, 10)
            continue
        if result.status_code in (429, 502, 503, 504):
            delay = _retry_delay(1, result.headers.get("Retry-After"))
            continue
        result.raise_for_status()
        data = result.json()
        if data.get("status") == "completed" or data.get("steps") and not data.get("status"):
            return data
        if data.get("status") not in ("queued", "in_progress"):
            raise RuntimeError(f"后台图像请求返回 {data.get('status')}，可按已记录的交互 ID 检查")
        delay = min(6, delay + 1)
    raise TimeoutError("后台拆层仍在处理，继续当前项目可取回同一笔请求")


class NanoBanana3Provider:
    def __init__(self, cfg, api_key=None, *, usage_dir=None):
        self.cfg = cfg
        self.api_key = api_key or resolve_gemini_api_key(cfg)
        self.usage_dir = Path(usage_dir) if usage_dir is not None else None

    async def _images(
        self,
        operation,
        prompt,
        source,
        paths,
        size,
        ratio=None,
        transparent=True,
        optional_indices=(),
    ):
        if not self.api_key:
            raise ValueError("Set GEMINI_API_KEY in the server environment")
        if size not in ("1K", "2K", "4K"):
            raise ValueError("支持 1K、2K 和 4K")
        inputs = []
        sources = source if isinstance(source, (list, tuple)) else [source] if source else []
        for image_path in sources:
            with Image.open(image_path) as im:
                if im.format == "PNG":
                    image_bytes = Path(image_path).read_bytes()
                elif im.format in {"JPEG", "WEBP"} and im.width * im.height <= 16_000_000:
                    normalized = io.BytesIO()
                    ImageOps.exif_transpose(im).convert("RGBA").save(normalized, format="PNG")
                    image_bytes = normalized.getvalue()
                else:
                    raise ValueError("原画需使用 PNG、JPEG 或 WebP 格式")
                if not ratio:

                    def distance(candidate):
                        a, b = map(int, candidate.split(":"))
                        return abs(a / b - im.width / im.height)

                    ratio = min(RATIOS, key=distance)
            inputs.append(
                {
                    "type": "image",
                    "mime_type": "image/png",
                    "data": base64.b64encode(image_bytes).decode(),
                }
            )
        inputs.append({"type": "text", "text": prompt})
        fmt = {"type": "image", "mime_type": "image/png", "image_size": size, "aspect_ratio": ratio}
        if transparent:
            fmt["background"] = "transparent"
        body = {
            "model": self.cfg.model,
            "input": inputs,
            "response_format": fmt,
            "generation_config": {"thinking_level": self.cfg.thinking_level},
        }
        start = time.monotonic()
        headers = {"Api-Revision": self.cfg.api_revision, "x-goog-api-key": self.api_key}
        timeout = httpx.Timeout(max(300, self.cfg.timeout_seconds), connect=12, pool=15, write=90)
        ledger = self.usage_dir or paths[0].parent / "usage"
        cost = ArtifactCost(
            provider=self.cfg.model,
            operation=operation,
            request_id=uuid4().hex,
            output_images=0,
            usage_known=False,
            status="usage_unknown",
        )
        tracking = None
        interaction = None
        resuming = False
        if len(paths) > 1:
            # Multi-output calls often outlive the gateway's synchronous connection. Keep the
            # remote handle outside the temporary pass folder so a new process can resume it.
            body["background"] = True
            digest = hashlib.sha256(
                json.dumps(
                    [self.cfg.endpoint, self.cfg.api_revision, body], sort_keys=True
                ).encode()
            ).hexdigest()
            tracking = ledger / "requests" / (digest + ".json")
            try:
                _save_request(tracking, {"receipt": cost.request_id}, reserve=True)
                write_receipt(ledger, cost)
            except FileExistsError:
                previous = json.loads(tracking.read_text())
                cost.request_id = previous["receipt"]
                interaction = previous.get("interaction_id")
                if not interaction:
                    raise RuntimeError(
                        "同一拆层请求已提交，尚无可查询的远端 ID；请先核对计费记录"
                    ) from None
                receipt = ledger / f"{cost.request_id}.json"
                if receipt.is_file():
                    cost = ArtifactCost.model_validate_json(receipt.read_text())
                resuming = True
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            reply = None
            try:
                if not interaction:
                    for attempt in range(3):
                        retry_after = None
                        try:
                            resp = await client.post(self.cfg.endpoint, json=body, headers=headers)
                        except (httpx.ConnectError, httpx.ConnectTimeout):
                            if attempt == 2:
                                if tracking:
                                    tracking.unlink(missing_ok=True)
                                raise
                        else:
                            if resp.status_code not in (429, 503) or attempt == 2:
                                if tracking and resp.status_code in (
                                    400,
                                    401,
                                    403,
                                    404,
                                    422,
                                    429,
                                    503,
                                ):
                                    tracking.unlink(missing_ok=True)
                                resp.raise_for_status()
                                break
                            retry_after = resp.headers.get("Retry-After")
                        delay = _retry_delay(attempt, retry_after)
                        if delay > timeout.read:
                            if tracking:
                                tracking.unlink(missing_ok=True)
                            resp.raise_for_status()
                        await asyncio.sleep(delay)
                    reply = resp.json()
                    interaction = reply.get("id")
                    if interaction and (
                        not isinstance(interaction, str)
                        or self.api_key in interaction
                        or len(interaction) > 512
                    ):
                        raise ValueError("Invalid interaction ID")
                    if tracking and interaction:
                        _save_request(
                            tracking, {"receipt": cost.request_id, "interaction_id": interaction}
                        )
                if (
                    tracking
                    and interaction
                    and (reply is None or reply.get("status") in ("queued", "in_progress"))
                ):
                    reply = await _poll_interaction(
                        client,
                        self.cfg.endpoint.rstrip("/") + "/" + quote(interaction, safe=""),
                        headers,
                        # Six full-resolution layer PNGs can still be transferring after the
                        # model finishes. GET can safely resume the paid interaction after one
                        # interrupted transfer, with the usual per-connection read timeout.
                        time.monotonic() + timeout.read * 3,
                    )
            except (httpx.TransportError, TimeoutError, asyncio.CancelledError, ValueError):
                # An interrupted GET does not invalidate a previously billed, validated reply.
                if not resuming:
                    cost.elapsed_seconds = time.monotonic() - start
                    write_receipt(ledger, cost)
                raise
        cost.elapsed_seconds = max(cost.elapsed_seconds, time.monotonic() - start)
        return self._accept(reply, ledger, cost, paths, transparent, optional_indices)

    def _accept(self, reply, ledger, cost, paths, transparent, optional_indices):
        operation = cost.operation
        cost.status = "validation_pending"
        write_receipt(ledger, cost)
        paths[0].parent.mkdir(parents=True, exist_ok=True)
        try:
            usage = reply.get("usage") or {}
            tokens = usage.get("total_output_tokens")
            if tokens is None:
                tokens = usage.get("output_tokens")
            if isinstance(tokens, int) and tokens >= 0:
                cost.output_tokens = tokens
                cost.usage_known = True
            blocks = [
                b
                for step in (reply.get("steps") or [])
                if step.get("type") == "model_output"
                for b in (step.get("content") or [])
                if b.get("type") == "image"
            ]
            cost.output_images = len(blocks)
            write_receipt(ledger, cost)
            if len(blocks) != len(paths):
                raise ValueError(f"{operation} 期望 {len(paths)} 张，实际收到 {len(blocks)} 张")
            result = []
            with tempfile.TemporaryDirectory(dir=paths[0].parent) as tmp:
                for idx, (block, path) in enumerate(zip(blocks, paths, strict=True)):
                    raw = base64.b64decode(block["data"], validate=True)
                    dest = Path(tmp) / path.name
                    with Image.open(io.BytesIO(raw)) as im:
                        if im.format != "PNG" or im.width * im.height > 16_000_000:
                            raise ValueError("格式或分辨率无效")
                        if result and im.size != (result[0].width, result[0].height):
                            raise ValueError(f"{operation} 第 {idx + 1} 层与本批画布尺寸不同")
                        im.load()
                        rgba = im.convert("RGBA")
                        lo, hi = rgba.getchannel("A").getextrema()
                        if (transparent or idx > 0) and lo > 32:
                            flat_white = all(
                                a >= 248 and b - a <= 2 for a, b in rgba.convert("RGB").getextrema()
                            )
                            if idx in optional_indices and lo >= 248 and flat_white:
                                Image.new("RGBA", im.size).save(dest)
                            else:
                                raise ValueError(f"{operation} 第 {idx + 1} 层缺少透明像素")
                        elif (transparent or idx > 0) and hi == 0 and idx not in optional_indices:
                            raise ValueError(f"{operation} 第 {idx + 1} 个必需图层为空")
                        if not dest.is_file():
                            rgba.save(dest)
                        result.append(
                            ImageArtifact(
                                path,
                                im.width,
                                im.height,
                                cost=cost if idx == 0 else None,
                                interaction_id=reply.get("id"),
                            )
                        )
                for path in paths:
                    (Path(tmp) / path.name).replace(path)
        except Exception:
            cost.status = "rejected"
            write_receipt(ledger, cost)
            raise
        cost.status = "accepted"
        write_receipt(ledger, cost)
        return result

    async def draw_with_references(self, prompt, references, out_path, *, original=None, size=None):
        first = (
            "Image 1 is the draft to revise. Preserve its identity and pose. " if original else ""
        )
        guide = (
            first
            + "Use the style reference images for paint handling, materials and light only. Draw the original character described below.\n"
        )
        return (
            await self._images(
                "style_guided_character",
                guide + prompt,
                ([original] if original else []) + list(references),
                [out_path],
                size or self.cfg.default_char_size,
                "3:4",
            )
        )[0]

    async def generate_transparent_character(self, prompt, out_path, aspect_ratio="3:4", size=None):
        return (
            await self._images(
                "character",
                prompt,
                None,
                [out_path],
                size or self.cfg.default_char_size,
                aspect_ratio,
            )
        )[0]

    async def isolate_character(self, image_path, out_path):
        return (
            await self._images(
                "isolate",
                "Remove the entire background. Preserve the character, pose, clothing, colors, framing and proportions exactly. Transparent outside the character.",
                image_path,
                [out_path],
                self.cfg.default_char_size,
            )
        )[0]

    async def generate_scene(self, prompt, out_path):
        return (
            await self._images(
                "scene",
                "Draw the following wide wallpaper scenery without characters, no text: " + prompt,
                None,
                [out_path],
                self.cfg.default_char_size,
                "16:9",
                transparent=False,
            )
        )[0]

    async def decompose_layers(
        self,
        image_path,
        layer_descriptions,
        out_dir,
        prefix,
        size=None,
        *,
        optional_indices=(),
    ):
        if not 3 <= len(layer_descriptions) <= 6:
            raise ValueError("拆层每次支持 3 至 6 层")
        prompt = (
            f"Decompose into exactly {len(layer_descriptions)} full-canvas registered PNG layers, ordered back to front. "
            "Keep all parts at their exact original coordinates, scale and orientation. Inpaint occluded anatomy. "
            + " ".join(f"({i + 1}) {spec}." for i, spec in enumerate(layer_descriptions))
        )
        paths = [out_dir / f"{prefix}{i}.png" for i in range(len(layer_descriptions))]
        return await self._images(
            prefix,
            prompt,
            image_path,
            paths,
            size or self.cfg.default_decomp_size,
            transparent=False,
            optional_indices=optional_indices,
        )

    async def edit_expression(self, head_image_path, instruction, out_path, size=None):
        return (
            await self._images(
                "expression",
                instruction,
                head_image_path,
                [out_path],
                size or self.cfg.default_variant_size,
            )
        )[0]
