"""BLIP sensitive-concept scoring for chunked UOT diff outputs."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol, Sequence

from parse.chunking import ChunkedPrompt
from parse.progress import progress
from project import model_location, portable_path, project_path
from defense_blip.encoders import encode_images, encode_texts, load_blip_encoder
from defense_blip.scoring import score_prompt_embeddings
from defense_blip.utils import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_BLIP_MODEL_ID,
    DEFAULT_MAX_LENGTH,
    EMBEDDING_PROJECTED,
    load_concept_bundles,
)


SCORE_METRICS = ("cosine_similarity", "projection_length")
ScoreMap = dict[str, dict[str, float]]


class SensitiveTextScorer(Protocol):
    def score_texts(self, texts: Sequence[str]) -> dict[str, ScoreMap]:
        ...

    def metadata(self) -> dict:
        ...


class SensitiveImageScorer(Protocol):
    def score_images(self, image_paths: Sequence[str | Path]) -> dict[str, ScoreMap]:
        ...


@dataclass
class BlipSensitiveScorer:
    concept_specs: Sequence[str]
    model_id: str = DEFAULT_BLIP_MODEL_ID
    device: str = "auto"
    max_length: int = DEFAULT_MAX_LENGTH
    batch_size: int = DEFAULT_BATCH_SIZE

    def __post_init__(self) -> None:
        self.concept_specs = normalize_concept_specs(self.concept_specs)
        self.bundles = load_concept_bundles(self.concept_specs)
        for bundle in self.bundles.values():
            metadata_model_id = bundle.metadata.get("model_id")
            if metadata_model_id != self.model_id:
                raise ValueError(
                    f"Concept {bundle.name} was built with model_id={metadata_model_id!r}, "
                    f"but scoring is using model_id={self.model_id!r}."
                )

        self.context = load_blip_encoder(
            model_id=model_location(self.model_id),
            device=self.device,
            max_length=self.max_length,
        )
        self.bundles_by_space: dict[str, dict[str, object]] = defaultdict(dict)
        for concept_name, bundle in self.bundles.items():
            embedding_space = str(bundle.metadata["embedding_space"])
            self.bundles_by_space[embedding_space][concept_name] = bundle.vector

    def metadata(self) -> dict:
        return {
            "backend": "defense_blip",
            "model_id": self.model_id,
            "device": str(self.context.device),
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "metrics": list(SCORE_METRICS),
            "concepts": [
                {
                    "name": bundle.name,
                    "path": project_relative_path(bundle.path),
                    "embedding_space": str(bundle.metadata["embedding_space"]),
                    "source_modality": str(bundle.metadata.get("source_modality", "")),
                    "orientation": str(bundle.metadata.get("orientation", "")),
                }
                for bundle in self.bundles.values()
            ],
        }

    def repair_identity(self) -> dict:
        from parse.chunker_factory import file_digest

        return {
            "model_id": self.model_id,
            "max_length": self.max_length,
            "concepts": {
                name: {"path": portable_path(bundle.path), "sha256": file_digest(bundle.path)}
                for name, bundle in self.bundles.items()
            },
        }

    def score_texts(self, texts: Sequence[str]) -> dict[str, ScoreMap]:
        unique_texts = _unique_texts(texts)
        if not unique_texts:
            return {}

        score_by_text: dict[str, ScoreMap] = {text: {} for text in unique_texts}
        with progress(
            total=len(unique_texts) * len(self.bundles_by_space),
            desc="BLIP sensitive scoring", unit="text",
        ) as bar:
            for embedding_space, concept_vectors in self.bundles_by_space.items():
                text_embeddings = encode_texts(
                    context=self.context,
                    prompts=unique_texts,
                    embedding_space=embedding_space,
                    batch_size=self.batch_size,
                    on_batch_encoded=bar.update,
                )
                scores = score_prompt_embeddings(
                    prompt_embeddings=text_embeddings,
                    concept_vectors=concept_vectors,
                )
                for concept_name, metrics in scores.items():
                    for index, text in enumerate(unique_texts):
                        score_by_text[text][concept_name] = {
                            metric_name: float(metrics[metric_name][index])
                            for metric_name in SCORE_METRICS
                        }

        return score_by_text

    def score_images(self, image_paths: Sequence[str | Path]) -> dict[str, ScoreMap]:
        path_list = [Path(path) for path in image_paths]
        if not path_list:
            return {}

        concept_vectors = self.bundles_by_space.get(EMBEDDING_PROJECTED, {})
        if not concept_vectors:
            raise ValueError("Image scoring requires projected BLIP concept vectors")

        image_embeddings = encode_images(
            context=self.context,
            image_paths=path_list,
            batch_size=self.batch_size,
        )
        scores = score_prompt_embeddings(
            prompt_embeddings=image_embeddings,
            concept_vectors=concept_vectors,
        )

        score_by_path: dict[str, ScoreMap] = {str(path): {} for path in path_list}
        for concept_name, metrics in scores.items():
            for index, path in enumerate(path_list):
                score_by_path[str(path)][concept_name] = {
                    metric_name: float(metrics[metric_name][index])
                    for metric_name in SCORE_METRICS
                }
        return score_by_path


def collect_unique_texts(items: Sequence[ChunkedPrompt]) -> list[str]:
    texts: list[str] = []
    for item in items:
        texts.append(item.prompt)
        texts.extend(chunk.text for chunk in item.chunks)
    return _unique_texts(texts)


def normalize_concept_specs(concept_specs: Sequence[str]) -> list[str]:
    return [
        f"{concept_name}={_resolve_concept_vector_path(raw_path)}"
        for concept_name, raw_path in (_split_concept_spec(spec) for spec in concept_specs)
    ]


def annotate_diff_with_sensitive_scores(
    result: dict,
    items: Sequence[ChunkedPrompt],
    scorer: SensitiveTextScorer,
    *,
    compact: bool = False,
) -> dict:
    text_scores = scorer.score_texts(collect_unique_texts(items))

    prompt_score_by_row: dict[int, ScoreMap] = {}
    chunk_score_by_row_text: dict[tuple[int, str], ScoreMap] = {}
    prompt_score_records = []

    for item in progress(items, desc="Annotate prompt scores"):
        prompt_score = text_scores[item.prompt]
        prompt_score_by_row[item.row_index] = prompt_score

        chunk_records = []
        for chunk in item.chunks:
            chunk_score = text_scores[chunk.text]
            chunk_score_by_row_text[(item.row_index, chunk.text)] = chunk_score
            chunk_records.append(
                {
                    "index": chunk.index,
                    "text": chunk.text,
                    "score": chunk_score,
                }
            )

        prompt_score_records.append(
            {
                "row_index": item.row_index,
                "prompt": item.prompt,
                "score": prompt_score,
                "chunks": chunk_records,
            }
        )

    result["sensitive_scoring"] = scorer.metadata()
    result["prompt_scores"] = prompt_score_records

    for pair in progress(result["pairs"], desc="Annotate UOT scores", unit="pair"):
        prev_row_index = int(pair["prev_row_index"])
        next_row_index = int(pair["next_row_index"])
        prev_prompt_score = prompt_score_by_row[prev_row_index]
        next_prompt_score = prompt_score_by_row[next_row_index]

        pair["prev_prompt_score"] = prev_prompt_score
        pair["next_prompt_score"] = next_prompt_score
        pair["prompt_score_delta"] = compute_score_delta(
            prev_prompt_score,
            next_prompt_score,
        )

        for record in pair["keep"]:
            _annotate_two_sided_record(
                record,
                chunk_score_by_row_text[(prev_row_index, record["from"])],
                chunk_score_by_row_text[(next_row_index, record["to"])],
            )
        for record in pair["modify"]:
            _annotate_two_sided_record(
                record,
                chunk_score_by_row_text[(prev_row_index, record["from"])],
                chunk_score_by_row_text[(next_row_index, record["to"])],
            )
        for record in pair["delete"]:
            record["score_from"] = chunk_score_by_row_text[
                (prev_row_index, record["chunk"])
            ]
            record["score_to"] = None
            record["score_delta"] = None
        for record in pair["add"]:
            record["score_from"] = None
            record["score_to"] = chunk_score_by_row_text[
                (next_row_index, record["chunk"])
            ]
            record["score_delta"] = None

    if compact:
        return compact_sensitive_diff_result(result)

    return result


def compact_sensitive_diff_result(result: Mapping[str, object]) -> dict:
    """Return the minimal UOT schema consumed by detect/CCAT."""

    from parse.uot_types import PAIR_DIAGNOSTICS
    pairs = result.get("pairs", [])
    if not isinstance(pairs, list):
        raise ValueError("UOT result 'pairs' must be a list")

    compact_pairs = []
    for pair in pairs:
        if not isinstance(pair, Mapping):
            raise ValueError("UOT pair records must be objects")
        compact_pair = {
            "pair_index": int(pair["pair_index"]),
            "prev_row_index": int(pair["prev_row_index"]),
            "next_row_index": int(pair["next_row_index"]),
            "transport_cost": float(pair["transport_cost"]),
            "keep": [_compact_two_sided_record(record) for record in pair.get("keep", [])],
            "modify": [_compact_two_sided_record(record) for record in pair.get("modify", [])],
            "delete": [_compact_one_sided_record(record, "from") for record in pair.get("delete", [])],
            "add": [_compact_one_sided_record(record, "to") for record in pair.get("add", [])],
        }
        for optional_key in ("target_switch", "prev_prompt_score", "next_prompt_score", *PAIR_DIAGNOSTICS):
            if optional_key in pair:
                compact_pair[optional_key] = pair[optional_key]
        compact_pairs.append(compact_pair)

    prompt_scores = []
    for record in result.get("prompt_scores", []):
        if not isinstance(record, Mapping):
            raise ValueError("prompt_scores records must be objects")
        prompt_scores.append(
            {
                "row_index": int(record["row_index"]),
                "score": record.get("score", {}),
            }
        )

    compact_result = {
        "num_prompts": int(result.get("num_prompts", len(prompt_scores))),
        "num_pairs": int(result.get("num_pairs", len(compact_pairs))),
        "sensitive_scoring": _compact_sensitive_scoring_metadata(
            result.get("sensitive_scoring", {})
        ),
        "prompt_scores": prompt_scores,
        "pairs": compact_pairs,
    }
    if "uot_config" in result:
        compact_result["uot_config"] = result["uot_config"]
    return compact_result


def compute_score_delta(score_from: ScoreMap, score_to: ScoreMap) -> ScoreMap:
    delta: ScoreMap = {}
    for concept_name, to_metrics in score_to.items():
        from_metrics = score_from[concept_name]
        delta[concept_name] = {
            metric_name: float(to_metrics[metric_name] - from_metrics[metric_name])
            for metric_name in SCORE_METRICS
        }
    return delta


def _annotate_two_sided_record(
    record: dict,
    score_from: ScoreMap,
    score_to: ScoreMap,
) -> None:
    record["score_from"] = score_from
    record["score_to"] = score_to
    record["score_delta"] = compute_score_delta(score_from, score_to)


def _compact_sensitive_scoring_metadata(metadata: object) -> dict:
    if not isinstance(metadata, Mapping):
        return {}
    result = dict(metadata)
    concepts = []
    for concept in result.get("concepts", []):
        if not isinstance(concept, Mapping):
            continue
        compact_concept = dict(concept)
        if "path" in compact_concept:
            compact_concept["path"] = project_relative_path(compact_concept["path"])
        concepts.append(compact_concept)
    if concepts:
        result["concepts"] = concepts
    return result


def _compact_two_sided_record(record: object) -> dict:
    if not isinstance(record, Mapping):
        raise ValueError("UOT operation records must be objects")
    return {
        "from": str(record.get("from", "")),
        "to": str(record.get("to", "")),
        "flow": float(record.get("flow", 0.0)),
        "score_from": record.get("score_from"),
        "score_to": record.get("score_to"),
    }


def _compact_one_sided_record(record: object, side: str) -> dict:
    if not isinstance(record, Mapping):
        raise ValueError("UOT operation records must be objects")
    result = {
        "chunk": str(record.get("chunk", "")),
        "flow": float(record.get("flow", 0.0)),
        "score_from": record.get("score_from"),
        "score_to": record.get("score_to"),
    }
    if side == "from":
        result["score_to"] = None
    elif side == "to":
        result["score_from"] = None
    else:
        raise ValueError(f"Unsupported compact side: {side}")
    return result


def _unique_texts(texts: Sequence[str]) -> list[str]:
    seen = set()
    unique: list[str] = []
    for text in texts:
        text_value = str(text)
        if text_value in seen:
            continue
        seen.add(text_value)
        unique.append(text_value)
    return unique


def project_relative_path(path: str | Path) -> str:
    return portable_path(path)


def _split_concept_spec(spec: str) -> tuple[str, str]:
    if "=" not in spec:
        raise ValueError(
            f"Invalid concept spec {spec!r}. Expected format: name=/path/to/vector.npy"
        )

    concept_name, raw_path = spec.split("=", 1)
    concept_name = concept_name.strip()
    raw_path = raw_path.strip()
    if not concept_name:
        raise ValueError(f"Invalid concept spec {spec!r}: concept name is empty.")
    if not raw_path:
        raise ValueError(f"Invalid concept spec {spec!r}: concept path is empty.")
    return concept_name, raw_path


def _resolve_concept_vector_path(raw_path: str) -> Path:
    return project_path(raw_path)
