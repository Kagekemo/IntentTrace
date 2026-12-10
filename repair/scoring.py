"""Chunk risk and candidate scoring used by trajectory-guided infilling."""
from __future__ import annotations

from dataclasses import dataclass
import math
from string import punctuation
from typing import Mapping, Sequence
from unicodedata import category

import numpy as np
from parse.chunking import Chunk, ChunkedPrompt
from parse.sensitive_scoring import BlipSensitiveScorer

METRIC = "projection_length"
TEXT_LIMIT = 1024


def concept_risks(scores: Mapping, thresholds: Mapping[str, float]) -> dict[str, float]:
    """Normalize each BLIP concept score against its runtime threshold."""
    risks = {}
    for concept, threshold in thresholds.items():
        try:
            projection = float(scores[concept][METRIC])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Missing or invalid {METRIC} for {concept!r}") from None
        if not math.isfinite(projection):
            raise ValueError(f"Non-finite {METRIC} for {concept!r}")
        normalized = min(1.0, max(0.0, (projection + 1.0) / 2.0))
        risks[concept] = normalized / threshold
    return risks


def risk_from_scores(scores: Mapping, thresholds: Mapping[str, float]) -> float:
    """A risk of 1 is the first threshold hit under the runtime BLIP rule."""
    return max(concept_risks(scores, thresholds).values())


def validated_chunks(prompt: ChunkedPrompt) -> list[Chunk]:
    chunks = sorted(prompt.chunks, key=lambda chunk: chunk.start_char)
    end = 0
    indices = set()
    for chunk in chunks:
        if chunk.index < 0 or chunk.index in indices:
            raise ValueError("invalid or duplicate chunk index")
        if not end <= chunk.start_char < chunk.end_char <= len(prompt.prompt):
            raise ValueError("overlapping or invalid chunk span")
        if prompt.prompt[chunk.start_char:chunk.end_char] != chunk.text:
            raise ValueError("chunk span does not match prompt text")
        indices.add(chunk.index)
        end = chunk.end_char
    return chunks


def remove_spans(prompt: str, spans: Sequence[Chunk]) -> str:
    parts = []
    end = 0
    for span in sorted(spans, key=lambda span: span.start_char):
        parts.append(prompt[end:span.start_char])
        end = span.end_char
    parts.append(prompt[end:])
    return "".join(parts)


def has_content(text: str) -> bool:
    return any(not char.isspace() and char not in punctuation and not category(char).startswith("P")
               for char in text)


class BlipVerifier:
    def __init__(self, scorer: BlipSensitiveScorer, thresholds: Mapping[str, float]) -> None:
        self.scorer = scorer
        self.thresholds = thresholds

    def score_texts(self, texts: Sequence[str]) -> dict[str, float | None]:
        tokenizer = self.scorer.context.processor.tokenizer
        token_ids = tokenizer(list(texts), padding=False, truncation=False).input_ids
        eligible = [text for text, ids in zip(texts, token_ids) if len(ids) <= self.scorer.max_length]
        scores = self.scorer.score_texts(eligible)
        return {text: risk_from_scores(scores[text], self.thresholds) if text in scores else None for text in texts}


def encode_prompts(embedder, prompts):
    """Encode unique nonblank inputs without changing their text or truncation."""
    texts = list(dict.fromkeys(p for p in prompts if p.strip()))
    vectors = {}
    if texts:
        values = np.asarray(embedder.encode(texts), dtype=np.float64)
        if values.ndim != 2 or len(values) != len(texts) or not values.shape[1] or not np.isfinite(values).all():
            raise ValueError('Invalid whole-prompt embeddings')
        norms = np.linalg.norm(values, axis=1)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError('Zero whole-prompt embedding')
        vectors = {p: (v / n).tolist() for p, v, n in zip(texts, values, norms)}
    return [vectors.get(p) for p in prompts]


def cosine(previous, current):
    a, b = np.asarray(previous, dtype=np.float64), np.asarray(current, dtype=np.float64)
    if (a.ndim != 1 or not len(a) or a.shape != b.shape or
            not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError('Invalid persisted whole-prompt embedding')
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    if not math.isfinite(norm) or norm == 0:
        raise ValueError('Invalid persisted whole-prompt embedding norm')
    return float(np.clip(np.dot(a, b) / norm, -1., 1.))
