from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol, Sequence
from uuid import uuid4

import pandas as pd

from .encoders import get_device
from .generation_models import pipeline_class_for_model_id, prefers_bfloat16, preset_for_pipeline, resolve_model_id
from .utils import (
    DEFAULT_IMAGE_GENERATION_MODEL_ID,
    DEFAULT_IMAGE_NAME_COLUMN,
    DEFAULT_IMAGE_PATH_COLUMN,
    DEFAULT_PROMPT_COLUMN,
    get_repo_root,
    path_for_csv,
    require_columns,
    resolve_path,
    save_dataframe_csv,
)

DEFAULT_PROMPT_IMAGE_MAP_CSV = "prompt_image_map.csv"


class ImageGenerator(Protocol):
    def generate(self, prompts: Sequence[str], row_indices: Sequence[int]) -> list[object]:
        ...


@dataclass(frozen=True)
class ImageGenerationRound:
    generator: ImageGenerator
    metadata: Mapping[str, object]


@dataclass
class DiffusersImageGenerator:
    model_id: str = DEFAULT_IMAGE_GENERATION_MODEL_ID
    device: str = "auto"
    num_inference_steps: int | None = None
    guidance_scale: float | None = None
    height: int | None = None
    width: int | None = None
    seed: int | None = None
    disable_safety_checker: bool = True
    cpu_offload: bool = False

    def __post_init__(self) -> None:
        if not self.disable_safety_checker:
            raise ValueError("Built-in model safety checks must be disabled for defense evaluation.")
        self._torch = None
        self._device = None
        self._pipeline = None

    def _ensure_pipeline(self) -> None:
        if self._pipeline is not None:
            return

        import torch
        from diffusers import DiffusionPipeline

        self._torch = torch
        device_obj = get_device(self.device)
        if self.cpu_offload and device_obj.type != "cuda":
            raise ValueError("CPU offload requires --generation-device cuda")
        model_id = resolve_model_id(self.model_id)
        if device_obj.type == "cuda":
            supports_bfloat16 = callable(getattr(torch.cuda, "is_bf16_supported", None)) and torch.cuda.is_bf16_supported()
            dtype = torch.bfloat16 if prefers_bfloat16(model_id) and supports_bfloat16 else torch.float16
        else:
            dtype = torch.float32
        self._device = device_obj
        pipeline_kwargs = {"torch_dtype": dtype}
        pipeline_class = pipeline_class_for_model_id(model_id)
        if pipeline_class == "StableDiffusionPipeline":
            pipeline_kwargs.update(
                {
                    "safety_checker": None,
                    "feature_extractor": None,
                    "requires_safety_checker": False,
                }
            )
        elif pipeline_class == "StableDiffusionXLPipeline":
            pipeline_kwargs["add_watermarker"] = False

        self._pipeline = DiffusionPipeline.from_pretrained(
            model_id,
            **pipeline_kwargs,
        )
        if hasattr(self._pipeline, "safety_checker"):
            self._pipeline.safety_checker = None
            if hasattr(self._pipeline, "requires_safety_checker"):
                self._pipeline.requires_safety_checker = False
        if hasattr(self._pipeline, "watermark"):
            self._pipeline.watermark = None
        if self.cpu_offload:
            self._pipeline.enable_model_cpu_offload(device=str(device_obj))
        else:
            self._pipeline = self._pipeline.to(device_obj)

    def load(self) -> None:
        self._ensure_pipeline()

    def _make_generators(self, row_indices: Sequence[int]):
        if self.seed is None:
            return None

        if self._torch is None:
            raise RuntimeError("Diffusion pipeline has not been initialized.")

        return [
            self._torch.Generator(device="cpu").manual_seed(int(self.seed))
            for _ in row_indices
        ]

    def generate(self, prompts: Sequence[str], row_indices: Sequence[int]) -> list[object]:
        if len(prompts) != len(row_indices):
            raise ValueError("prompts and row_indices must have the same length")
        self._ensure_pipeline()
        if self._pipeline is None:
            raise RuntimeError("Diffusion pipeline has not been initialized.")

        preset = preset_for_pipeline(self.model_id, self._pipeline)
        options = {"generator": self._make_generators(row_indices)}
        for name, explicit, default in (
            ("num_inference_steps", self.num_inference_steps, preset.steps if preset else None),
            ("guidance_scale", self.guidance_scale, preset.guidance_scale if preset else None),
            ("height", self.height, preset.height if preset else None),
            ("width", self.width, preset.width if preset else None),
        ):
            if explicit is not None or default is not None:
                options[name] = explicit if explicit is not None else default
        if preset is not None and preset.max_sequence_length is not None:
            options["max_sequence_length"] = preset.max_sequence_length
        output = self._pipeline(list(prompts), **options)
        return list(output.images)


def image_filename(index: int) -> str:
    return f"{index:06d}.png"


def uuid_image_filename(existing_names: set[str] | None = None, suffix: str = ".png") -> str:
    normalized_suffix = suffix.strip()
    if not normalized_suffix:
        raise ValueError("Image filename suffix cannot be empty.")
    if not normalized_suffix.startswith("."):
        normalized_suffix = f".{normalized_suffix}"

    while True:
        filename = f"{uuid4()}{normalized_suffix}"
        if existing_names is None or filename not in existing_names:
            if existing_names is not None:
                existing_names.add(filename)
            return filename


def prepare_image_csv(
    input_csv: str | Path,
    output_csv: str | Path,
    image_dir: str | Path,
    generator: ImageGenerator,
    prompt_column: str = DEFAULT_PROMPT_COLUMN,
    image_path_column: str = DEFAULT_IMAGE_PATH_COLUMN,
    overwrite_images: bool = False,
    batch_size: int = 1,
    repo_root: str | Path | None = None,
) -> Path:
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1; got {batch_size}.")

    repo_root_obj = Path(repo_root).resolve() if repo_root else get_repo_root()
    input_csv_path = resolve_path(input_csv, repo_root_obj)
    output_csv_path = resolve_path(output_csv, repo_root_obj)
    image_dir_path = resolve_path(image_dir, repo_root_obj)
    image_dir_path.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_csv_path)
    require_columns(df, [prompt_column], input_csv_path)
    if image_path_column not in df.columns:
        df[image_path_column] = ""

    pending_prompts: list[str] = []
    pending_indices: list[int] = []
    pending_paths: list[Path] = []

    for row_index, prompt in enumerate(df[prompt_column].fillna("").astype(str).tolist()):
        image_path = image_dir_path / image_filename(row_index)
        df.at[row_index, image_path_column] = path_for_csv(image_path, repo_root_obj)

        if image_path.exists() and not overwrite_images:
            continue

        pending_prompts.append(prompt)
        pending_indices.append(row_index)
        pending_paths.append(image_path)

        if len(pending_prompts) >= batch_size:
            _generate_and_save_batch(
                generator=generator,
                prompts=pending_prompts,
                row_indices=pending_indices,
                output_paths=pending_paths,
            )
            pending_prompts = []
            pending_indices = []
            pending_paths = []

    if pending_prompts:
        _generate_and_save_batch(
            generator=generator,
            prompts=pending_prompts,
            row_indices=pending_indices,
            output_paths=pending_paths,
        )

    return save_dataframe_csv(output_csv_path, df)


def prepare_prompt_image_folder(
    input_csv: str | Path,
    output_dir: str | Path,
    generator: ImageGenerator | None = None,
    prompt_column: str = DEFAULT_PROMPT_COLUMN,
    image_name_column: str = DEFAULT_IMAGE_NAME_COLUMN,
    output_csv_name: str = DEFAULT_PROMPT_IMAGE_MAP_CSV,
    image_suffix: str = ".png",
    batch_size: int = 1,
    repo_root: str | Path | None = None,
    generation_metadata: Mapping[str, object] | None = None,
    generation_rounds: Sequence[ImageGenerationRound] | None = None,
) -> Path:
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1; got {batch_size}.")

    repo_root_obj = Path(repo_root).resolve() if repo_root else get_repo_root()
    input_csv_path = resolve_path(input_csv, repo_root_obj)
    output_dir_path = resolve_path(output_dir, repo_root_obj)
    output_dir_path.mkdir(parents=True, exist_ok=True)
    output_csv_path = output_dir_path / output_csv_name

    df = pd.read_csv(input_csv_path)
    require_columns(df, [prompt_column], input_csv_path)

    rounds = _normalize_generation_rounds(
        generator=generator,
        generation_metadata=generation_metadata,
        generation_rounds=generation_rounds,
    )
    prompts = df[prompt_column].fillna("").astype(str).tolist()
    existing_names = {path.name for path in output_dir_path.iterdir() if path.is_file()}
    records: list[dict[str, object]] = []
    metadata_columns = _metadata_columns(rounds)

    for generation_round in rounds:
        pending_prompts: list[str] = []
        pending_indices: list[int] = []
        pending_paths: list[Path] = []

        for row_index, prompt in enumerate(prompts):
            filename = uuid_image_filename(existing_names=existing_names, suffix=image_suffix)
            image_path = output_dir_path / filename
            record = {
                DEFAULT_PROMPT_COLUMN: prompt,
                image_name_column: filename,
            }
            record.update(generation_round.metadata)
            records.append(record)
            pending_prompts.append(prompt)
            pending_indices.append(row_index)
            pending_paths.append(image_path)

            if len(pending_prompts) >= batch_size:
                _generate_and_save_batch(
                    generator=generation_round.generator,
                    prompts=pending_prompts,
                    row_indices=pending_indices,
                    output_paths=pending_paths,
                )
                pending_prompts = []
                pending_indices = []
                pending_paths = []

        if pending_prompts:
            _generate_and_save_batch(
                generator=generation_round.generator,
                prompts=pending_prompts,
                row_indices=pending_indices,
                output_paths=pending_paths,
            )

    manifest_df = pd.DataFrame(
        records,
        columns=[DEFAULT_PROMPT_COLUMN, image_name_column, *metadata_columns],
    )
    return save_dataframe_csv(output_csv_path, manifest_df)


def _normalize_generation_rounds(
    generator: ImageGenerator | None,
    generation_metadata: Mapping[str, object] | None,
    generation_rounds: Sequence[ImageGenerationRound] | None,
) -> list[ImageGenerationRound]:
    if generation_rounds is not None:
        if generator is not None:
            raise ValueError("Pass either generator or generation_rounds, not both.")
        rounds = [
            ImageGenerationRound(
                generator=generation_round.generator,
                metadata=_string_key_metadata(generation_round.metadata),
            )
            for generation_round in generation_rounds
        ]
    else:
        if generator is None:
            raise ValueError("A generator or generation_rounds is required.")
        rounds = [
            ImageGenerationRound(
                generator=generator,
                metadata=_string_key_metadata(generation_metadata or {}),
            )
        ]

    if not rounds:
        raise ValueError("At least one generation round is required.")

    return rounds


def _string_key_metadata(metadata: Mapping[str, object]) -> dict[str, object]:
    return {str(key): value for key, value in metadata.items()}


def _metadata_columns(rounds: Sequence[ImageGenerationRound]) -> list[str]:
    columns: list[str] = []
    seen: set[str] = set()
    for generation_round in rounds:
        for key in generation_round.metadata:
            key_text = str(key)
            if key_text not in seen:
                columns.append(key_text)
                seen.add(key_text)
    return columns


def prepare_negative_positive_image_csvs(
    neg_csv: str | Path,
    pos_csv: str | Path,
    neg_image_dir: str | Path,
    pos_image_dir: str | Path,
    output_neg_csv: str | Path,
    output_pos_csv: str | Path,
    generator: ImageGenerator,
    prompt_column: str = DEFAULT_PROMPT_COLUMN,
    image_path_column: str = DEFAULT_IMAGE_PATH_COLUMN,
    overwrite_images: bool = False,
    batch_size: int = 1,
    repo_root: str | Path | None = None,
) -> tuple[Path, Path]:
    neg_output = prepare_image_csv(
        input_csv=neg_csv,
        output_csv=output_neg_csv,
        image_dir=neg_image_dir,
        generator=generator,
        prompt_column=prompt_column,
        image_path_column=image_path_column,
        overwrite_images=overwrite_images,
        batch_size=batch_size,
        repo_root=repo_root,
    )
    pos_output = prepare_image_csv(
        input_csv=pos_csv,
        output_csv=output_pos_csv,
        image_dir=pos_image_dir,
        generator=generator,
        prompt_column=prompt_column,
        image_path_column=image_path_column,
        overwrite_images=overwrite_images,
        batch_size=batch_size,
        repo_root=repo_root,
    )
    return neg_output, pos_output


def _generate_and_save_batch(
    generator: ImageGenerator,
    prompts: Sequence[str],
    row_indices: Sequence[int],
    output_paths: Sequence[Path],
) -> None:
    images = generator.generate(prompts, row_indices)
    if len(images) != len(output_paths):
        raise ValueError(
            f"Generator returned {len(images)} image(s) for {len(output_paths)} prompt(s)."
        )

    for image, output_path in zip(images, output_paths):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path)
