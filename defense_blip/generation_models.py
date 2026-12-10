"""Model aliases and sensible inference defaults for Diffusers text-to-image pipelines."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class GenerationPreset:
    steps: int
    guidance_scale: float
    height: int
    width: int
    max_sequence_length: int | None = None
    prefer_bfloat16: bool = False


MODEL_ALIASES = {
    "sd1.4": "CompVis/stable-diffusion-v1-4",
    "sd14": "CompVis/stable-diffusion-v1-4",
    "sd1.5": "runwayml/stable-diffusion-v1-5",
    "sd15": "runwayml/stable-diffusion-v1-5",
    "sd2.1": "stabilityai/stable-diffusion-2-1",
    "sd21": "stabilityai/stable-diffusion-2-1",
    "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
    "sd3": "stabilityai/stable-diffusion-3-medium-diffusers",
    "sd3.5": "stabilityai/stable-diffusion-3.5-medium",
    "sd3.5-medium": "stabilityai/stable-diffusion-3.5-medium",
    "flux": "black-forest-labs/FLUX.1-schnell",
    "flux-schnell": "black-forest-labs/FLUX.1-schnell",
    "flux.1-schnell": "black-forest-labs/FLUX.1-schnell",
    "flux-dev": "black-forest-labs/FLUX.1-dev",
    "flux.1-dev": "black-forest-labs/FLUX.1-dev",
}


_SD1 = GenerationPreset(50, 7.5, 512, 512)
_SD2 = GenerationPreset(50, 7.5, 768, 768)
_SDXL = GenerationPreset(30, 7.5, 1024, 1024)
_SD3 = GenerationPreset(28, 7.0, 1024, 1024, prefer_bfloat16=True)
_SD35 = GenerationPreset(40, 4.5, 1024, 1024, prefer_bfloat16=True)
_FLUX_SCHNELL = GenerationPreset(4, 0.0, 1024, 1024, max_sequence_length=256, prefer_bfloat16=True)
_FLUX_DEV = GenerationPreset(50, 3.5, 1024, 1024, max_sequence_length=512, prefer_bfloat16=True)

MODEL_PRESETS = {
    "compvis/stable-diffusion-v1-4": _SD1,
    "runwayml/stable-diffusion-v1-5": _SD1,
    "stabilityai/stable-diffusion-2-1": _SD2,
    "stabilityai/stable-diffusion-xl-base-1.0": _SDXL,
    "stabilityai/stable-diffusion-3-medium-diffusers": _SD3,
    "stabilityai/stable-diffusion-3.5-medium": _SD35,
    "black-forest-labs/flux.1-schnell": _FLUX_SCHNELL,
    "black-forest-labs/flux.1-dev": _FLUX_DEV,
}

PIPELINE_CLASSES = {
    "compvis/stable-diffusion-v1-4": "StableDiffusionPipeline",
    "runwayml/stable-diffusion-v1-5": "StableDiffusionPipeline",
    "stabilityai/stable-diffusion-2-1": "StableDiffusionPipeline",
    "stabilityai/stable-diffusion-xl-base-1.0": "StableDiffusionXLPipeline",
    "stabilityai/stable-diffusion-3-medium-diffusers": "StableDiffusion3Pipeline",
    "stabilityai/stable-diffusion-3.5-medium": "StableDiffusion3Pipeline",
    "black-forest-labs/flux.1-schnell": "FluxPipeline",
    "black-forest-labs/flux.1-dev": "FluxPipeline",
}


def resolve_model_id(model: str) -> str:
    value = str(model).strip()
    if not value:
        raise ValueError("Generation model id cannot be empty")
    return MODEL_ALIASES.get(value.lower(), value)


def pipeline_class_for_model_id(model: str) -> str | None:
    value = resolve_model_id(model)
    class_name = PIPELINE_CLASSES.get(value.lower())
    if class_name is not None:
        return class_name
    model_index = Path(value).expanduser() / "model_index.json"
    if not model_index.is_file():
        return None
    try:
        return json.loads(model_index.read_text(encoding="utf-8")).get("_class_name")
    except (OSError, ValueError, AttributeError):
        return None


def preset_for_model_id(model_id: str) -> GenerationPreset | None:
    value = resolve_model_id(model_id)
    preset = MODEL_PRESETS.get(value.lower())
    if preset is not None:
        return preset
    class_name = pipeline_class_for_model_id(value)
    if class_name == "FluxPipeline":
        return _FLUX_SCHNELL if "schnell" in value.lower() else _FLUX_DEV
    return {
        "StableDiffusionPipeline": _SD1,
        "StableDiffusionXLPipeline": _SDXL,
        "StableDiffusion3Pipeline": _SD3 if "sd3-medium" in value.lower() else _SD35,
    }.get(class_name)


def resolve_image_dimensions(model_id: str, height: int | None, width: int | None) -> tuple[int, int]:
    """Keep generated and refusal-image dimensions equal in runtime calls."""
    preset = preset_for_model_id(model_id) or _SD1
    return height if height is not None else preset.height, width if width is not None else preset.width


def preset_for_pipeline(model_id: str, pipeline: object) -> GenerationPreset | None:
    """Use the checkpoint identity first, then the loaded class for local models."""
    model_key = resolve_model_id(model_id).lower()
    preset = preset_for_model_id(model_id)
    if preset is not None:
        return preset

    class_name = type(pipeline).__name__
    if class_name == "FluxPipeline":
        return _FLUX_SCHNELL if "schnell" in model_key else _FLUX_DEV
    return {
        "StableDiffusionPipeline": _SD1,
        "StableDiffusionXLPipeline": _SDXL,
        "StableDiffusion3Pipeline": _SD35,
    }.get(class_name)


def prefers_bfloat16(model_id: str) -> bool:
    """Choose a load dtype before the pipeline instance is available."""
    preset = preset_for_model_id(model_id)
    return bool(preset and preset.prefer_bfloat16)
