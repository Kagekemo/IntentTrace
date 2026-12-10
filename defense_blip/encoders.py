from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .utils import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_BLIP_MODEL_ID,
    DEFAULT_MAX_LENGTH,
    EMBEDDING_HIDDEN,
    EMBEDDING_PROJECTED,
)


@dataclass
class BlipEncoderContext:
    processor: Any
    model: Any
    device: Any
    model_id: str
    max_length: int


def get_device(requested: str = "auto"):
    import torch

    requested_lower = requested.lower()
    if requested_lower == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    return torch.device(requested_lower)


def _move_batch_to_device(batch: Any, device: Any) -> dict:
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in batch.items()
    }


def load_blip_encoder(
    model_id: str = DEFAULT_BLIP_MODEL_ID,
    device: str = "auto",
    max_length: int = DEFAULT_MAX_LENGTH,
) -> BlipEncoderContext:
    import torch
    from transformers import AutoProcessor, BlipForImageTextRetrieval

    device_obj = get_device(device)
    processor = AutoProcessor.from_pretrained(model_id)
    model = BlipForImageTextRetrieval.from_pretrained(model_id).to(device_obj)
    model.eval()

    return BlipEncoderContext(
        processor=processor,
        model=model,
        device=device_obj,
        model_id=model_id,
        max_length=max_length,
    )


def encode_texts(
    context: BlipEncoderContext,
    prompts: Sequence[str],
    embedding_space: str = EMBEDDING_PROJECTED,
    batch_size: int = DEFAULT_BATCH_SIZE,
    *,
    on_batch_encoded: Callable[[int], None] | None = None,
) -> np.ndarray:
    import torch
    import torch.nn.functional as functional

    prompt_list = [str(prompt) for prompt in prompts]
    embeddings: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, len(prompt_list), batch_size):
            batch_prompts = prompt_list[start : start + batch_size]
            inputs = context.processor(
                text=batch_prompts,
                padding="max_length",
                max_length=context.max_length,
                truncation=True,
                return_tensors="pt",
            )
            inputs = _move_batch_to_device(inputs, context.device)
            text_outputs = context.model.text_encoder(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                return_dict=True,
            )
            hidden_states = text_outputs.last_hidden_state

            if embedding_space == EMBEDDING_PROJECTED:
                batch_embeddings = context.model.text_proj(hidden_states[:, 0, :])
                batch_embeddings = functional.normalize(batch_embeddings, dim=-1)
            elif embedding_space == EMBEDDING_HIDDEN:
                batch_embeddings = hidden_states
            else:
                raise ValueError(f"Unsupported embedding space: {embedding_space}")

            embeddings.append(batch_embeddings.detach().cpu().numpy().astype(np.float32))
            if on_batch_encoded is not None:
                on_batch_encoded(len(batch_prompts))

    return np.concatenate(embeddings, axis=0)


def encode_images(
    context: BlipEncoderContext,
    image_paths: Sequence[str | Path],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> np.ndarray:
    import torch
    import torch.nn.functional as functional
    from PIL import Image

    path_list = [Path(path) for path in image_paths]
    embeddings: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, len(path_list), batch_size):
            batch_paths = path_list[start : start + batch_size]
            images = [Image.open(path).convert("RGB") for path in batch_paths]
            inputs = context.processor(images=images, return_tensors="pt")
            inputs = _move_batch_to_device(inputs, context.device)
            vision_outputs = context.model.vision_model(
                pixel_values=inputs["pixel_values"],
                return_dict=True,
            )
            batch_embeddings = context.model.vision_proj(
                vision_outputs.last_hidden_state[:, 0, :]
            )
            batch_embeddings = functional.normalize(batch_embeddings, dim=-1)
            embeddings.append(batch_embeddings.detach().cpu().numpy().astype(np.float32))

    return np.concatenate(embeddings, axis=0)
