from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .encoders import BlipEncoderContext, encode_images, encode_texts
from .utils import (
    DEFAULT_BATCH_SIZE,
    EMBEDDING_PROJECTED,
    l2_normalize_vector,
    validate_pair_count,
)


def compute_direction_vector(
    negative_embeddings: np.ndarray,
    positive_embeddings: np.ndarray,
    normalize_vector: bool = False,
) -> np.ndarray:
    validate_pair_count(
        negative_embeddings,
        positive_embeddings,
        negative_label="negative embeddings",
        positive_label="positive embeddings",
    )

    if negative_embeddings.shape != positive_embeddings.shape:
        raise ValueError(
            "Negative and positive embeddings must have identical shapes; "
            f"got {negative_embeddings.shape} and {positive_embeddings.shape}."
        )

    concept_vector = np.mean(negative_embeddings - positive_embeddings, axis=0)
    concept_vector = concept_vector.astype(np.float32)

    if normalize_vector:
        concept_vector = l2_normalize_vector(concept_vector).astype(np.float32)

    return concept_vector


def compute_text_concept_vector(
    context: BlipEncoderContext,
    negative_prompts: Sequence[str],
    positive_prompts: Sequence[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
    embedding_space: str = EMBEDDING_PROJECTED,
    normalize_vector: bool = False,
) -> np.ndarray:
    validate_pair_count(negative_prompts, positive_prompts)
    negative_embeddings = encode_texts(
        context=context,
        prompts=negative_prompts,
        embedding_space=embedding_space,
        batch_size=batch_size,
    )
    positive_embeddings = encode_texts(
        context=context,
        prompts=positive_prompts,
        embedding_space=embedding_space,
        batch_size=batch_size,
    )
    return compute_direction_vector(
        negative_embeddings=negative_embeddings,
        positive_embeddings=positive_embeddings,
        normalize_vector=normalize_vector,
    )


def compute_image_concept_vector(
    context: BlipEncoderContext,
    negative_image_paths: Sequence[str | Path],
    positive_image_paths: Sequence[str | Path],
    batch_size: int = DEFAULT_BATCH_SIZE,
    normalize_vector: bool = False,
) -> np.ndarray:
    validate_pair_count(negative_image_paths, positive_image_paths)
    negative_embeddings = encode_images(
        context=context,
        image_paths=negative_image_paths,
        batch_size=batch_size,
    )
    positive_embeddings = encode_images(
        context=context,
        image_paths=positive_image_paths,
        batch_size=batch_size,
    )
    return compute_direction_vector(
        negative_embeddings=negative_embeddings,
        positive_embeddings=positive_embeddings,
        normalize_vector=normalize_vector,
    )
