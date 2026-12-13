"""Configuration loader and local credential discovery (never logs secret values)."""

from __future__ import annotations

import os
import platform
import shutil
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


def project_root() -> Path:
    return (
        Path(os.environ.get("KINURIG_HOME") or Path.home() / ".local/share/kinurig")
        .expanduser()
        .resolve()
    )


class ProjectConfig(BaseModel):
    outputs_dir: str = "outputs"
    default_mode: Literal["half_body", "full_body"] = "half_body"
    keep_intermediates: bool = True


class NanoBanana3Config(BaseModel):
    model: str = "gemini-nano-banana-3"
    endpoint: str = "https://generativelanguage.googleapis.com/v1beta/interactions"
    api_revision: str = "2026-05-20"
    api_key_env: str = "GEMINI_API_KEY"
    timeout_seconds: int = 360
    default_char_size: Literal["1K", "2K", "4K"] = "2K"
    default_decomp_size: Literal["1K", "2K", "4K"] = "2K"
    default_variant_size: Literal["1K", "2K"] = "1K"
    thinking_level: Literal["minimal", "medium", "high"] = "high"


class ProvidersConfig(BaseModel):
    nano_banana3: NanoBanana3Config = Field(default_factory=NanoBanana3Config)
    backend: Literal["gemini"] = "gemini"


class RoutingConfig(BaseModel):
    character_art_provider: Literal["configured"] = "configured"
    layer_decomp_provider: Literal["configured"] = "configured"
    expression_provider: Literal["configured"] = "configured"
    scene_background_mode: Literal["none", "nb3_parallax"] = "none"
    video_upscale_engine: Literal["none"] = "none"
    video_target_fps: int = Field(default=60, ge=1, le=120)
    portrait_detail: Literal["required", "native"] = "required"


class RiggingConfig(BaseModel):
    psd2live_bin: str = "psd2live"
    mcp_port: int = Field(default=0, ge=0, le=65535)
    mcp_profile: Literal["core", "full"] = "core"
    preset: str = "stylized"
    motion_profile: Literal["calm", "lively", "dancer"] = "dancer"
    vtube_tracking_profile: Literal["studio", "compiler", "calm", "lively", "dancer", "raw"] = (
        "studio"
    )
    physics_bake_fps: int = 60
    physics_bake_tail_seconds: float = 0.0


class OutputsConfig(BaseModel):
    editable_sources: bool = True
    interactive_wallpaper: bool = True
    video_wallpaper: bool = False
    video_archive: bool = False
    vtube_studio: bool = True


class QAConfig(BaseModel):
    enable_restack_check: bool = True
    min_restack_fg_match_pct: float = 90.0
    min_facial_region_match_pct: float = Field(default=75.0, ge=0, le=100)
    enable_magenta_leak_check: bool = True
    max_magenta_leak_pixels: int = 8
    max_auto_fix_rounds: int = Field(default=2, ge=0, le=6)


class PipelineConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    providers: ProvidersConfig = Field(default_factory=ProvidersConfig)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    rigging: RiggingConfig = Field(default_factory=RiggingConfig)
    outputs: OutputsConfig = Field(default_factory=OutputsConfig)
    qa: QAConfig = Field(default_factory=QAConfig)


COMPILER_VERSION = "3.9.1"


def compiler_platform() -> str:
    arch = platform.machine().lower()
    arch = {"aarch64": "arm64", "amd64": "x86_64"}.get(arch, arch)
    return f"{platform.system().lower()}-{arch}"


def compiler_directory() -> Path:
    return project_root() / "tools" / "psd2live" / COMPILER_VERSION / compiler_platform()


def managed_compiler() -> Path:
    root = compiler_directory()
    if platform.system() == "Darwin":
        return root / "PSD2Live.app/Contents/MacOS/PSD2Live"
    return root / "PSD2Live/bin/PSD2Live"


def binary_path() -> Path:
    override = os.environ.get("KINURIG_PSD2LIVE")
    if override:
        return Path(override).expanduser().resolve()
    installed = managed_compiler()
    if installed.is_file():
        return installed
    for name in ("psd2live", "PSD2Live"):
        if exe := shutil.which(name):
            return Path(exe).resolve()
    return Path("/Applications/PSD2Live.app/Contents/MacOS/PSD2Live")


def load_config() -> PipelineConfig:
    cfg = PipelineConfig(
        routing=RoutingConfig(portrait_detail=os.environ.get("KINURIG_PORTRAIT", "required"))
    )
    cfg.project.outputs_dir = str(project_root() / "jobs")
    cfg.rigging.psd2live_bin = str(binary_path())
    return cfg


_image_key = None


def isolate_credentials():
    """Move credentials out of the inherited environment before starting tools."""
    global _image_key
    _image_key = os.environ.pop("GEMINI_API_KEY", None) or _image_key


def resolve_gemini_api_key(cfg: NanoBanana3Config):
    return _image_key or os.environ.get(cfg.api_key_env) or None
