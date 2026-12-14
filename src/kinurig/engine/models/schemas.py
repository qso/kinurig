"""Pydantic schemas strictly aligned with psd2live-layout v1 and multi-purpose delivery."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Valid layer ID regex per PSD2Live LAYOUT_MANIFEST.md: [A-Za-z0-9_.:#-]{1,96}
_LAYER_ID_RE = re.compile(r"^[A-Za-z0-9_.:#-]{1,96}$")


class CanvasSize(BaseModel):
    width: int = Field(..., ge=1, le=8192)
    height: int = Field(..., ge=1, le=8192)

    @model_validator(mode="after")
    def _check_megapixel_limit(self) -> CanvasSize:
        if self.width * self.height > 16_000_000:
            raise ValueError(f"Canvas exceeds PSD2Live 16 MP limit: {self.width}x{self.height}")
        return self


class LayoutImageRef(BaseModel):
    path: str
    width: int = Field(..., ge=1)
    height: int = Field(..., ge=1)

    @field_validator("path")
    @classmethod
    def _validate_relative_path(cls, value: str) -> str:
        if "\\" in value or value.startswith("/") or ":" in value:
            raise ValueError(
                f"Layout image path must be POSIX relative without drive/leading slash: {value}"
            )
        parts = value.split("/")
        if any(p in ("", ".", "..") for p in parts):
            raise ValueError(f"Layout image path contains forbidden segment: {value}")
        return value


class LayoutRect(BaseModel):
    left: float
    top: float
    width: float = Field(..., gt=0)
    height: float = Field(..., gt=0)


class LayoutVariant(BaseModel):
    type: Literal["none", "toggle", "switch"] = "none"
    parameter: str | None = None
    switch_id: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_variant_fields(self) -> LayoutVariant:
        if self.type in ("toggle", "switch") and not self.parameter:
            raise ValueError(f"variant.type={self.type!r} requires a non-empty parameter")
        if self.type == "switch" and self.switch_id is None:
            raise ValueError("variant.type='switch' requires switch_id >= 0")
        return self


class LayoutGroup(BaseModel):
    path: str
    visible: bool = True
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)


class LayoutLayer(BaseModel):
    """Single layer entry strictly matching PSD2Live `psd2live-layout` v1."""

    name: str = Field(..., min_length=1, max_length=128)
    image: LayoutImageRef
    rect: LayoutRect
    id: str | None = None
    group: str | None = None
    tags: list[str] = Field(default_factory=list)
    variant: LayoutVariant | None = None
    visible: bool = True
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    reference: bool = False

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str | None) -> str | None:
        if value is not None and not _LAYER_ID_RE.match(value):
            raise ValueError(f"Invalid layer id {value!r}; must match {_LAYER_ID_RE.pattern}")
        return value

    @model_validator(mode="after")
    def _validate_side_tags(self) -> LayoutLayer:
        lower_tags = {t.lower() for t in self.tags}
        if "left" in lower_tags and "right" in lower_tags:
            raise ValueError(f"Layer {self.name!r} cannot have both 'left' and 'right' tags")
        return self


class LayoutManifest(BaseModel):
    """Root `psd2live-layout` v1 manifest (layers ordered back-to-front / painter's order)."""

    format: Literal["psd2live-layout"] = "psd2live-layout"
    version: Literal[1] = 1
    name: str = "character"
    canvas: CanvasSize
    groups: list[LayoutGroup] = Field(default_factory=list)
    layers: list[LayoutLayer] = Field(..., min_length=1, max_length=4096)

    @model_validator(mode="after")
    def _validate_uniqueness(self) -> LayoutManifest:
        group_paths = [g.path for g in self.groups]
        if len(group_paths) != len(set(group_paths)):
            raise ValueError("Duplicate group paths in LayoutManifest.groups")
        ids = [layer.id for layer in self.layers if layer.id is not None]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate layer IDs in LayoutManifest.layers")
        return self


class SceneLayer(BaseModel):
    """Decoupled background/foreground wallpaper scene layer (NEVER imported into PSD2Live rig)."""

    name: str
    kind: Literal["image", "loop_video"] = "image"
    path: str
    depth: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
        description="-1.0 far background, 0.0 character plane, +1.0 foreground particles/overlay",
    )
    parallax_strength: float = Field(default=12.0, ge=0.0)


MotionProfile = Literal["calm", "lively", "dancer"]
ArtStyle = Literal["pseudo_3d_painterly", "cel_anime", "custom"]
PosePack = Literal["hand_fan"]


class SceneSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    mode: Literal["none", "nb3_parallax"] = "none"
    prompt: str = Field(default="", max_length=4000)

    @model_validator(mode="after")
    def _scene_prompt(self):
        if self.mode != "none" and not self.prompt:
            raise ValueError("请填写独立壁纸场景的描述")
        return self


class ArmGestureSpec(BaseModel):
    """A separately painted arm and hand that attach to the character's own shoulder."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,23}$")
    label: str = Field(min_length=1, max_length=40)
    side: Literal["left", "right"]
    prompt: str = Field(min_length=3, max_length=1200)


class CharacterSpec(BaseModel):
    """Art, performance and delivery choices shared between the agent and Studio."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: str = Field(default="", max_length=60)
    identity: str = Field(min_length=1, max_length=8000)
    framing: Literal["half_body", "full_body"] = "full_body"
    motion_profile: MotionProfile = "lively"
    stance: Literal["balanced", "authored"] = "balanced"
    art_style_preset: ArtStyle = "pseudo_3d_painterly"
    style_reference_images: list[str] = Field(default_factory=list, max_length=2)
    pose_packs: list[PosePack] = Field(default_factory=list, max_length=3)
    arm_gestures: list[ArmGestureSpec] = Field(default_factory=list, max_length=2)

    dynamic_elements: list[str] = Field(default_factory=list, max_length=16)
    expressions: list[Literal["blush", "star_eyes", "heart_eyes", "tears"]] = Field(
        default_factory=lambda: ["blush", "star_eyes"]
    )
    scene: SceneSpec = Field(default_factory=SceneSpec)
    art_provider: Literal["configured"] = "configured"

    @model_validator(mode="after")
    def check_gesture_channels(self):
        if len({g.id for g in self.arm_gestures}) != len(self.arm_gestures):
            raise ValueError("替换手势需要各自的 ID")
        sides = [g.side for g in self.arm_gestures] + (
            ["right"] if "hand_fan" in self.pose_packs else []
        )
        if len(set(sides)) != len(sides):
            raise ValueError("同侧手臂已分配一个可独立触发的替换姿势")
        if any(g.id in self.pose_packs for g in self.arm_gestures):
            raise ValueError("手势 ID 与道具姿势重复")
        return self

    @field_validator("dynamic_elements", "expressions", "pose_packs")
    @classmethod
    def _unique(cls, values):
        if any(not v or len(v) > 300 for v in values):
            raise ValueError("每项可动部件描述应为 1 到 300 字")
        return list(dict.fromkeys(values))

    @field_validator("style_reference_images")
    @classmethod
    def _stored_references(cls, values):
        if any(not re.fullmatch(r"style_refs/[0-9a-f]{64}\.png", value) for value in values):
            raise ValueError("请上传画风参考，或在 draft 命令中传入本地图片")
        return list(dict.fromkeys(values))

    def artwork_prompt(self) -> str:
        style = {
            "pseudo_3d_painterly": (
                "Painterly anime character illustration. Model the cheeks, eyelids, jaw and collarbones "
                "in soft planes of warm and cool light. Keep the nose delicate and Live2D-friendly "
                "(a tiny soft highlight and subtle understated tip shadow, avoiding heavy symmetrical "
                "front-facing nose-bridge outlines or dark nostril walls that break at 3/4 yaw). "
                "Use fine coloured contours, broken edges, luminous layered irises, subtle lower-lid "
                "reflected light, silk with changing sheen, and overlapping locks with airy translucent ends. "
                "Keep the face readable at full length."
            ),
            "cel_anime": "Clean cel animation finish with controlled flat shadow shapes and fine ink.",
            "custom": "",
        }[self.art_style_preset]
        props = (
            "The neutral costume has both hands empty; the folding fan and its holding hand are a separate pose."
            if "hand_fan" in self.pose_packs
            else ""
        )
        framing = "Frame the head, torso and both hands."
        if self.framing == "full_body":
            stance = (
                "Use a comfortable balanced neutral standing pose with each knee tracking over its own ankle, "
                "weight over the midfoot, gently lifted posture, feet pointing mostly toward the viewer, "
                "a slight natural turnout only."
                if self.stance == "balanced"
                else "Preserve the specified stance and orientation of the feet."
            )
            framing = (
                "Full figure, entire hair, both hands, both knees, heels and soles are in frame. "
                f"Leave breathing room above and below. {stance} "
                "Keep both complete hands and footwear distinct, with room to animate each limb."
            )
        return (
            f"Create one finished, beautifully illustrated, rig-ready Live2D character. {framing} "
            "Front view, open expressive eyes, relaxed closed lips, shoulders level, arms slightly "
            "separated from ribs. Transparent outside the figure. No scenery, text, floor, panels "
            "or ground shadows. Preserve asymmetry of costume details.\n"
            + "\n".join(filter(None, (style, self.identity, props)))
            + "\nIndependently movable design elements: "
            + ", ".join(self.dynamic_elements)
        )


class JobSpec(BaseModel):
    """User-facing input specification for one generation job."""

    job_id: str
    auto_generate: bool = False
    character_prompt: str | None = None
    input_image: Path | None = None
    scene_prompt: str | None = None
    mode: Literal["half_body", "full_body"] = "half_body"
    motion_profile: MotionProfile | None = None
    expressions: list[str] = Field(
        default_factory=lambda: ["mouth_open", "eye_close", "star_eyes", "blush"]
    )

    @model_validator(mode="after")
    def _validate_source(self) -> JobSpec:
        if not self.character_prompt and not self.input_image:
            raise ValueError("Either character_prompt or input_image must be provided")
        return self


class ArtifactCost(BaseModel):
    provider: str
    operation: str
    output_images: int = 1
    output_tokens: int = 0
    estimated_usd: float | None = None
    elapsed_seconds: float = 0.0
    request_id: str | None = None
    usage_known: bool = True
    status: str = "accepted"


class QAReport(BaseModel):
    passed: bool
    restack_psnr_db: float | None = None
    restack_fg_match_pct: float | None = None
    magenta_eye_leak_px: int | None = None
    magenta_mouth_leak_px: int | None = None
    export_losses: list[dict] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    eye_spacing: dict = Field(default_factory=dict)
    head_pose: dict = Field(default_factory=dict)
    lip_transition: dict = Field(default_factory=dict)
    stance: dict = Field(default_factory=dict)
    part_isolation: str | None = None
    duplicate_paint: str | None = None
    video_seam: str | None = None
    performance: dict = Field(default_factory=dict)
    turn_review: dict | None = None
    strand_review: dict | None = None


class DeliveryManifest(BaseModel):
    """Top-level manifest written to outputs/<job_id>/manifest.json."""

    format: Literal["live2d-delivery"] = "live2d-delivery"
    version: Literal[1] = 1
    job_id: str
    title: str = ""
    mode: Literal["half_body", "full_body"]
    motion_profile: MotionProfile | None = None
    status: str = "ready"
    review: dict | None = None
    artifacts: dict[str, str] = Field(default_factory=dict)
    layers: int | None = None
    part_controls: list[dict] = Field(default_factory=list)
    editable_sources_dir: str | None = None
    interactive_wallpaper_dir: str | None = None
    video_wallpaper_dir: str | None = None
    vtube_studio_dir: str | None = None
    costs: list[ArtifactCost] = Field(default_factory=list)
    total_estimated_usd: float | None = None
    unpriced_requests: int = 0
    qa: QAReport | None = None
