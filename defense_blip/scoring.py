from __future__ import annotations

from typing import Dict, Mapping

import numpy as np

from .utils import EPSILON, flatten_embeddings, flatten_vector


def score_prompt_embeddings(
    prompt_embeddings: np.ndarray,
    concept_vectors: Mapping[str, np.ndarray],
) -> Dict[str, Dict[str, np.ndarray]]:
    flat_prompt_embeddings = flatten_embeddings(prompt_embeddings)
    prompt_norms = np.linalg.norm(flat_prompt_embeddings, axis=1)

    results: Dict[str, Dict[str, np.ndarray]] = {}
    for concept_name, concept_vector in concept_vectors.items():
        flat_concept = flatten_vector(concept_vector)
        if flat_prompt_embeddings.shape[1] != flat_concept.shape[0]:
            raise ValueError(
                f"Shape mismatch for concept {concept_name}: prompt vectors flatten "
                f"to {flat_prompt_embeddings.shape[1]}, concept flattens to "
                f"{flat_concept.shape[0]}."
            )

        concept_norm = float(np.linalg.norm(flat_concept))
        if concept_norm <= EPSILON:
            raise ValueError(f"Concept vector {concept_name} has zero norm.")

        dot_values = flat_prompt_embeddings @ flat_concept
        cosine_similarity = dot_values / (prompt_norms * concept_norm + EPSILON)
        projection_length = dot_values / (concept_norm + EPSILON)

        results[concept_name] = {
            "cosine_similarity": cosine_similarity.astype(np.float32),
            "projection_length": projection_length.astype(np.float32),
        }

    return results
