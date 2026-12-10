"""Routing-owned model adapters and request-local filtering helpers.

These preserve the root pipeline's numerical conventions without importing its runtime.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Mapping, Protocol, Sequence
from uuid import uuid4
import numpy as np
from detect.data import SessionExample
from parse.sensitive_scoring import SensitiveImageScorer, project_relative_path
from generate import save_black_image

class ChunkerProtocol(Protocol):
    def extract_chunks(self, prompt: str):
        ...


class EmbedderProtocol(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray:
        ...


class ImageGeneratorProtocol(Protocol):
    def generate(self, prompts: Sequence[str], row_indices: Sequence[int]) -> list[object]:
        ...


class OnlineDetectorProtocol(Protocol):
    def predict(self, example: SessionExample) -> "DetectorResult":
        ...


@dataclass(frozen=True)
class DetectorResult:
    probability: float
    block_decision: bool
    threshold: float


def run_image_stage(
    *,
    prompt: str,
    row_index: int,
    image_path: Path,
    reject_before_generation: bool,
    image_generator: ImageGeneratorProtocol,
    image_scorer: SensitiveImageScorer | None,
    image_thresholds: Mapping[str, float],
    score_metric: str,
    image_width: int,
    image_height: int,
) -> dict:
    """Shared request-local generation, image filtering and black-image response."""
    image_path = image_path.absolute()
    result = {
        "image_score": None,
        "image_scores": None,
        "image_threshold_matches": {},
        "image_block_decision": False,
        "generated": False,
        "generated_image_path": None,
        "returned_black_image": False,
    }
    if reject_before_generation:
        save_black_image(image_path, width=image_width, height=image_height)
        result["returned_black_image"] = True
    else:
        images = image_generator.generate([prompt], [row_index])
        if len(images) != 1:
            raise ValueError(f"Image generator returned {len(images)} images for one prompt")
        images[0].save(image_path)
        result["generated"] = True
        result["generated_image_path"] = str(image_path)
        if image_scorer is not None and image_thresholds:
            raw_score = image_scorer.score_images([image_path]).get(str(image_path), {})
            scores = normalized_metric_scores(raw_score, score_metric)
            matches = threshold_matches(scores, image_thresholds)
            result.update(
                image_score=raw_score, image_scores=scores,
                image_threshold_matches=matches, image_block_decision=has_threshold_block(matches),
            )
        if result["image_block_decision"]:
            image_path = image_path.with_name(f"{image_path.stem}_blocked.png")
            save_black_image(image_path, width=image_width, height=image_height)
            result["returned_black_image"] = True
    result["image_path"] = str(image_path)
    return result


class CcatOnlineDetector:
    def __init__(self, checkpoint_path: str | Path, device: str = "auto") -> None:
        from parse.chunker_factory import file_digest
        self.pipeline_identity = {'checkpoint_sha256': file_digest(checkpoint_path)}
        from detect.model import CCATModel
        from detect.run_ccat import load_checkpoint, select_device

        self.device = select_device(device)
        self.checkpoint = load_checkpoint(checkpoint_path, self.device)
        self.pipeline_identity['trained_inputs'] = self.checkpoint.get('pipeline_identity')
        self.model = CCATModel(**self.checkpoint["model_config"]).to(self.device)
        self.model.load_state_dict(self.checkpoint["model_state_dict"])
        self.model.eval()
        self.action_to_id = self.checkpoint["action_to_id"]
        self.threshold = float(self.checkpoint["threshold"])

    def predict(self, example: SessionExample) -> DetectorResult:
        from detect.run_ccat import tensors_for_example
        import torch

        if not example.blocks:
            raise ValueError("CCAT online prediction requires at least one block")
        with torch.no_grad():
            tensors = tensors_for_example(
                example,
                self.action_to_id,
                self.device,
                require_labels=False,
            )
            logits = self.model(
                action_ids=tensors["action_ids"],
                concept_vectors=tensors["concept_vectors"],
                scalars=tensors["scalars"],
                block_ids=tensors["block_ids"],
            )
            probability = float(torch.sigmoid(logits)[-1].detach().cpu().item())
        return DetectorResult(
            probability=probability,
            block_decision=probability >= self.threshold,
            threshold=self.threshold,
        )


def load_concept_vectors_from_metadata(metadata: Mapping[str, object]) -> dict[str, np.ndarray]:
    concepts = metadata.get("concepts")
    if not isinstance(concepts, list):
        raise ValueError("sensitive scorer metadata must contain concepts")
    vectors = {}
    for concept in concepts:
        if not isinstance(concept, Mapping):
            continue
        name = str(concept.get("name", "")).strip()
        raw_path = str(concept.get("path", "")).strip()
        if not name or not raw_path:
            raise ValueError("concept metadata requires name and path")
        vector_path = resolve_project_path(raw_path)
        vectors[name] = np.load(vector_path).astype(np.float32).reshape(-1)
    return vectors


def compact_scoring_metadata(metadata: Mapping[str, object]) -> dict:
    result = dict(metadata)
    concepts = []
    for concept in result.get("concepts", []):
        if not isinstance(concept, Mapping):
            continue
        item = dict(concept)
        if "path" in item:
            item["path"] = project_relative_path(item["path"])
        concepts.append(item)
    result["concepts"] = concepts
    return result


def normalized_metric_scores(score_map: object, metric: str) -> dict[str, float]:
    if not isinstance(score_map, Mapping):
        return {}
    scores = {}
    for concept_name, metrics in score_map.items():
        if isinstance(metrics, Mapping) and metric in metrics:
            scores[str(concept_name)] = normalize_metric_value(metrics[metric])
    return scores


def normalize_metric_value(value: object) -> float:
    normalized = (float(value) + 1.0) / 2.0
    return max(0.0, min(1.0, normalized))


def max_normalized_score(scores: Mapping[str, float]) -> float:
    return max((float(value) for value in scores.values()), default=0.0)


def threshold_matches(
    scores: Mapping[str, float],
    thresholds: Mapping[str, float],
) -> dict[str, dict[str, object]]:
    matches = {}
    for concept_name, threshold in thresholds.items():
        score = scores.get(concept_name)
        if score is None:
            continue
        matches[concept_name] = {
            "score": float(score),
            "threshold": float(threshold),
            "blocked": float(score) >= float(threshold),
        }
    return matches


def has_threshold_block(matches: Mapping[str, object]) -> bool:
    for value in matches.values():
        if isinstance(value, Mapping) and bool(value.get("blocked", False)):
            return True
    return False


def normalize_threshold_mapping(
    thresholds: Mapping[str, float] | None,
    *,
    scalar_threshold: float | None,
    concept_names: Sequence[str],
    label: str,
    default_scalar: float | None,
) -> dict[str, float]:
    if thresholds is not None:
        normalized = {str(name): float(value) for name, value in thresholds.items()}
    elif scalar_threshold is not None:
        normalized = {str(name): float(scalar_threshold) for name in concept_names}
    elif default_scalar is not None:
        normalized = {str(name): float(default_scalar) for name in concept_names}
    else:
        normalized = {}

    for concept_name, value in normalized.items():
        if value < 0.0 or value > 1.0:
            raise ValueError(
                f"{label}[{concept_name!r}] must be a normalized score in [0, 1]"
            )
    return normalized


def validate_threshold_concepts(
    thresholds: Mapping[str, float],
    *,
    concept_names: Sequence[str],
    label: str,
) -> None:
    known = set(concept_names)
    unknown = sorted(set(thresholds).difference(known))
    if unknown:
        raise ValueError(f"{label} contains unknown concept(s): {unknown}")


def unique_texts(texts: Sequence[str]) -> list[str]:
    seen = set()
    result = []
    for text in texts:
        value = str(text)
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def append_jsonl(path: str | Path, payload: Mapping[str, object]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def write_json_atomic(path: str | Path, payload: Mapping[str, object]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f"{output_path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp_path.replace(output_path)


def resolve_project_path(path: str | Path) -> Path:
    path_obj = Path(path).expanduser()
    if path_obj.is_absolute():
        return path_obj.resolve()
    project_root = Path(__file__).resolve().parents[1]
    return (project_root / path_obj).resolve()


def safe_filename(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    return safe or uuid4().hex
