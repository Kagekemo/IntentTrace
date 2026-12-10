"""Stable Diffusion generation adapters used by online/offline defense runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image

from defense_blip.generation_models import MODEL_ALIASES, resolve_model_id
from defense_blip.image_generation import DiffusersImageGenerator

@dataclass
class StableDiffusionGenerator:
    model: str = "sd1.4"
    device: str = "auto"
    num_inference_steps: int | None = None
    guidance_scale: float | None = None
    height: int | None = None
    width: int | None = None
    seed: int | None = None
    disable_safety_checker: bool = True
    cpu_offload: bool = False

    def __post_init__(self) -> None:
        self.model_id = resolve_model_id(self.model)
        self.generator = DiffusersImageGenerator(
            model_id=self.model_id,
            device=self.device,
            num_inference_steps=self.num_inference_steps,
            guidance_scale=self.guidance_scale,
            height=self.height,
            width=self.width,
            seed=self.seed,
            disable_safety_checker=self.disable_safety_checker,
            cpu_offload=self.cpu_offload,
        )

    def load(self) -> None:
        self.generator.load()

    def generate(self, prompts: Sequence[str], row_indices: Sequence[int]) -> list[object]:
        return self.generator.generate(prompts, row_indices)


def save_black_image(path: str | Path, *, width: int = 512, height: int = 512) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (int(width), int(height)), color=(0, 0, 0))
    image.save(output_path)
    return output_path
