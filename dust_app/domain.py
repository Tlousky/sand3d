from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
from typing import Literal

from PIL import Image

FormMode = Literal["parts", "flat"]
ExecFormMode = Literal["auto", "parts", "flat"]
PrecisionMode = Literal["int8", "nf4", "bf16"]
PrecisionChoice = Literal["auto", "nf4", "bf16", "int8"]
InputMode = Literal["text", "single_image", "multi_image"]
SizeKind = Literal["auto", "largest_dimension", "bbox"]

VISION_TOKEN = "<|vision_start|><|image_pad|><|vision_end|>"


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class BBoxSpec:
    min_xyz: tuple[int, int, int]
    max_xyz: tuple[int, int, int]

    def __post_init__(self) -> None:
        if len(self.min_xyz) != 3 or len(self.max_xyz) != 3:
            raise ValueError("bbox min_xyz and max_xyz must have 3 coordinates")
        if not all(_is_strict_int(v) for v in (*self.min_xyz, *self.max_xyz)):
            raise ValueError("bbox coordinates must be integers")
        for axis, (lo, hi) in enumerate(zip(self.min_xyz, self.max_xyz)):
            if lo >= hi:
                raise ValueError(f"bbox min must be strictly less than max on axis {axis}: {lo} >= {hi}")

    def to_dict(self) -> dict[str, list[int]]:
        return {"min": list(self.min_xyz), "max": list(self.max_xyz)}


@dataclass(frozen=True)
class SizeSpec:
    kind: SizeKind = "auto"
    largest_dimension: int | None = None
    bbox: BBoxSpec | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("auto", "largest_dimension", "bbox"):
            raise ValueError(f"invalid SizeKind: {self.kind!r}")
        if self.largest_dimension is not None and self.bbox is not None:
            raise ValueError("largest_dimension and bbox are mutually exclusive")
        if self.kind == "auto":
            if self.largest_dimension is not None or self.bbox is not None:
                raise ValueError("auto size cannot set largest_dimension or bbox")
        elif self.kind == "largest_dimension":
            if not _is_strict_int(self.largest_dimension) or self.largest_dimension <= 0:
                raise ValueError("largest_dimension must be a positive integer in millimetres")
        elif self.kind == "bbox":
            if not isinstance(self.bbox, BBoxSpec):
                raise ValueError("bbox size requires a BBoxSpec")


@dataclass(frozen=True)
class HeaderSpec:
    form: FormMode = "parts"
    joints: bool = False
    size: SizeSpec = field(default_factory=SizeSpec)

    def __post_init__(self) -> None:
        if self.form not in ("parts", "flat"):
            raise ValueError(f"invalid form: {self.form!r}")
        if not isinstance(self.joints, bool):
            raise ValueError("joints must be a bool")
        if not isinstance(self.size, SizeSpec):
            raise ValueError("size must be a SizeSpec")

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "task": "generate",
            "lang": "sand3d",
            "version": "1.x.x",
            "form": self.form,
            "joints": self.joints,
        }
        if self.size.kind == "bbox" and self.size.bbox is not None:
            payload["bbox"] = self.size.bbox.to_dict()
        elif self.size.kind == "largest_dimension" and self.size.largest_dimension is not None:
            payload["largest_dimension"] = self.size.largest_dimension
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"), ensure_ascii=False)


def white_background(image: Image.Image) -> Image.Image:
    if image.mode == "RGB":
        return image.copy()
    rgba = image.convert("RGBA")
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return Image.alpha_composite(white, rgba).convert("RGB")


def photo_size(width: int, height: int, max_pixels: int = 512 * 512) -> tuple[int, int]:
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    if max_pixels < 32 * 32:
        raise ValueError("max_pixels must be at least 1024")
    w = max(32, round(width / 32) * 32)
    h = max(32, round(height / 32) * 32)
    if w * h > max_pixels:
        beta = math.sqrt(width * height / max_pixels)
        w = max(32, math.floor(width / beta / 32) * 32)
        h = max(32, math.floor(height / beta / 32) * 32)
    return w, h


def prepare_view(image: Image.Image, preserve_resolution: bool = False) -> Image.Image:
    rgb = white_background(image)
    max_pixels = 768 * 768 if preserve_resolution else 512 * 512
    target_w, target_h = photo_size(rgb.width, rgb.height, max_pixels=max_pixels)
    if (rgb.width, rgb.height) == (target_w, target_h):
        return rgb
    return rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)


@dataclass(frozen=True)
class ViewSpec:
    images: tuple[Image.Image, ...]
    preserve_resolution: bool = False
    shuffle_views: bool = False
    order_seed: str = "0"
    image_instruction: str = ""

    def __post_init__(self) -> None:
        imgs = tuple(self.images)
        object.__setattr__(self, "images", imgs)
        if not (1 <= len(imgs) <= 4):
            raise ValueError(f"ViewSpec requires 1 to 4 images, got {len(imgs)}")
        if not all(isinstance(im, Image.Image) for im in imgs):
            raise ValueError("all items in ViewSpec.images must be PIL.Image.Image instances")


@dataclass(frozen=True)
class GenerationRequest:
    mode: InputMode
    header: HeaderSpec = field(default_factory=HeaderSpec)
    text: str = ""
    views: ViewSpec | None = None
    temperature: float = 0.0
    seed: int = 0
    max_new_tokens: int = 16384

    def __post_init__(self) -> None:
        if self.mode not in ("text", "single_image", "multi_image"):
            raise ValueError(f"invalid InputMode: {self.mode!r}")
        if not isinstance(self.header, HeaderSpec):
            raise ValueError("header must be a HeaderSpec")
        if isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float)) or not math.isfinite(self.temperature) or self.temperature < 0.0:
            raise ValueError("temperature must be a non-negative finite number")
        if not _is_strict_int(self.seed) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if not _is_strict_int(self.max_new_tokens) or not (1 <= self.max_new_tokens <= 32768):
            raise ValueError("max_new_tokens must be between 1 and 32768")
        if self.mode == "text":
            if not self.text.strip():
                raise ValueError("text mode requires a non-empty prompt")
            if self.views is not None:
                raise ValueError("text mode must not include views")
        elif self.mode == "single_image":
            if self.views is None or len(self.views.images) != 1:
                raise ValueError("single_image mode requires exactly 1 image")
        elif self.mode == "multi_image":
            if self.views is None or not (1 <= len(self.views.images) <= 4):
                raise ValueError("multi_image mode requires 1 to 4 images")

    def build_prompt(self) -> tuple[str, list[Image.Image]]:
        header_json = self.header.to_json()
        if self.mode == "text":
            user = f"{header_json}\n\n{self.text.strip()}"
            prepared: list[Image.Image] = []
        else:
            assert self.views is not None
            order = list(range(len(self.views.images)))
            if self.views.shuffle_views and len(order) > 1:
                random.Random(self.views.order_seed).shuffle(order)
            prepared = [
                prepare_view(self.views.images[idx], preserve_resolution=self.views.preserve_resolution)
                for idx in order
            ]
            vision_block = "\n".join(VISION_TOKEN for _ in prepared)
            user = f"{header_json}\n\n{vision_block}"
            instruction = self.views.image_instruction.strip()
            if instruction:
                user = f"{user}\n\n{instruction}"
        prompt = (
            "<|im_start|>system\n"
            "You are a Sandflow 3D model.<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        return prompt, prepared


@dataclass(frozen=True)
class GenerationReceipt:
    model_id: str
    precision: PrecisionMode
    header_json: str
    mode: InputMode
    num_views: int
    prompt_tokens: int
    completion_tokens: int
    elapsed_s: float
    temperature: float
    seed: int


@dataclass(frozen=True)
class ExecutionRequest:
    code: str
    form: ExecFormMode = "auto"
    strict_booleans: bool = True
    timeout_s: float = 240.0
    unit_scale: float = 0.001

    def __post_init__(self) -> None:
        if self.form not in ("auto", "parts", "flat"):
            raise ValueError(f"invalid ExecFormMode: {self.form!r}")
        if not isinstance(self.strict_booleans, bool):
            raise ValueError("strict_booleans must be a bool")
        if isinstance(self.timeout_s, bool) or not isinstance(self.timeout_s, (int, float)) or not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if isinstance(self.unit_scale, bool) or not isinstance(self.unit_scale, (int, float)) or not math.isfinite(self.unit_scale) or self.unit_scale <= 0:
            raise ValueError("unit_scale must be positive")


@dataclass(frozen=True)
class ExecutionResult:
    ok: bool
    glb_path: Path | None = None
    code_path: Path | None = None
    cleaned_code: str = ""
    resolved_form: FormMode | None = None
    elapsed_s: float = 0.0
    mesh_count: int = 0
    vertex_count: int = 0
    face_count: int = 0
    material_count: int = 0
    stdout: str = ""
    stderr: str = ""
    error: str | None = None
