from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from tqdm.auto import tqdm
from project import model_location, resolve_cli_paths

from defense_blip.encoders import encode_images, encode_texts, load_blip_encoder
from defense_blip.scoring import score_prompt_embeddings
from defense_blip.utils import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_BLIP_MODEL_ID,
    DEFAULT_IMAGE_EXTENSIONS,
    DEFAULT_MAX_LENGTH,
    DEFAULT_PROMPT_COLUMN,
    EMBEDDING_PROJECTED,
    require_columns,
    collect_image_paths,
    load_concept_bundles,
    resolve_path,
)


SCORE_METRICS = ("cosine_similarity", "projection_length", "score")
DEFAULT_OUTPUT_DIR = "evaluation/output/defense_blip"
AUTO_CSV_ENCODINGS = ("utf-8", "utf-8-sig", "gb18030", "gbk", "cp1252", "latin1")
LOW_FPR_OPERATING_POINT = 0.05


@dataclass(frozen=True)
class ConceptSpec:
    name: str
    sensitive_type: str
    vector_path: str

    def to_concept_arg(self) -> str:
        return f"{self.name}={self.vector_path}"


@dataclass(frozen=True)
class TextDatasetSpec:
    dataset_name: str
    csv_path: str
    prompt_column: str
    csv_encoding: str | None = None
    sensitive_type: str = "benign"


@dataclass(frozen=True)
class ImageDatasetSpec:
    dataset_name: str
    image_dir: str
    recursive: bool
    image_extensions: tuple[str, ...]
    sensitive_type: str = "benign"


@dataclass(frozen=True)
class TextEvalConfig:
    concepts: tuple[ConceptSpec, ...]
    benign_dataset: TextDatasetSpec
    positive_datasets: tuple[TextDatasetSpec, ...]


@dataclass(frozen=True)
class ImageEvalConfig:
    concepts: tuple[ConceptSpec, ...]
    benign_dataset: ImageDatasetSpec
    positive_datasets: tuple[ImageDatasetSpec, ...]


@dataclass(frozen=True)
class ScoreArtifact:
    modality: str
    dataset_name: str
    sensitive_type: str
    role: str
    score_path: Path
    num_rows: int
    concepts: tuple[ConceptSpec, ...]


@dataclass(frozen=True)
class ModalityRunResult:
    modality: str
    benign_artifact: ScoreArtifact
    positive_artifacts: tuple[ScoreArtifact, ...]


def load_text_eval_config(path: str | Path) -> TextEvalConfig:
    payload = _load_json(path)
    concepts = _parse_concepts(payload)
    return TextEvalConfig(
        concepts=concepts,
        benign_dataset=_parse_text_dataset(
            payload.get("benign_dataset"),
            "benign_dataset",
            require_sensitive_type=False,
        ),
        positive_datasets=tuple(
            _parse_text_dataset(item, f"positive_datasets[{index}]")
            for index, item in enumerate(_require_list(payload, "positive_datasets"))
        ),
    )


def load_image_eval_config(path: str | Path) -> ImageEvalConfig:
    payload = _load_json(path)
    concepts = _parse_concepts(payload)
    return ImageEvalConfig(
        concepts=concepts,
        benign_dataset=_parse_image_dataset(
            payload.get("benign_dataset"),
            "benign_dataset",
            require_sensitive_type=False,
        ),
        positive_datasets=tuple(
            _parse_image_dataset(item, f"positive_datasets[{index}]")
            for index, item in enumerate(_require_list(payload, "positive_datasets"))
        ),
    )


def run_evaluation(
    *,
    text_config_path: str | Path | None = None,
    image_config_path: str | Path | None = None,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    seed: int = 42,
    model_id: str = DEFAULT_BLIP_MODEL_ID,
    device: str = "auto",
    max_length: int = DEFAULT_MAX_LENGTH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    show_progress: bool = True,
) -> dict:
    if text_config_path is None and image_config_path is None:
        raise ValueError("At least one of text_config_path or image_config_path is required.")

    output_path = Path(output_dir).expanduser().resolve()
    score_dir = output_path / "scores"
    pair_dir = output_path / "pairs"
    score_dir.mkdir(parents=True, exist_ok=True)
    pair_dir.mkdir(parents=True, exist_ok=True)

    modality_results: list[ModalityRunResult] = []
    if text_config_path is not None:
        text_config = load_text_eval_config(text_config_path)
        modality_results.append(
            _run_text_config(
                config=text_config,
                score_dir=score_dir,
                model_id=model_id,
                device=device,
                max_length=max_length,
                batch_size=batch_size,
                show_progress=show_progress,
            )
        )

    if image_config_path is not None:
        image_config = load_image_eval_config(image_config_path)
        modality_results.append(
            _run_image_config(
                config=image_config,
                score_dir=score_dir,
                model_id=model_id,
                device=device,
                max_length=max_length,
                batch_size=batch_size,
                show_progress=show_progress,
            )
        )

    metrics_rows: list[dict] = []
    pair_artifacts: list[dict] = []
    modality_iter = tqdm(
        modality_results,
        desc="Evaluating modalities",
        unit="modality",
        disable=not show_progress,
    )
    for result in modality_iter:
        modality_iter.set_postfix_str(f"current={result.modality}")
        result_rows, result_pairs = _evaluate_modality_result(
            result,
            pair_dir=pair_dir,
            seed=seed,
            show_progress=show_progress,
        )
        metrics_rows.extend(result_rows)
        pair_artifacts.extend(result_pairs)

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_path = output_path / "metrics_long.csv"
    metrics_df.to_csv(metrics_path, index=False)

    summary = _build_metrics_summary(metrics_rows)
    summary_path = output_path / "metrics_summary.json"
    _write_json(summary_path, summary)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "text_config": str(Path(text_config_path).resolve()) if text_config_path else None,
        "image_config": str(Path(image_config_path).resolve()) if image_config_path else None,
        "output_dir": str(output_path),
        "seed": int(seed),
        "model_id": model_id,
        "device": device,
        "max_length": int(max_length),
        "batch_size": int(batch_size),
        "score_artifacts": [
            _artifact_to_dict(artifact)
            for result in modality_results
            for artifact in (result.benign_artifact, *result.positive_artifacts)
        ],
        "pair_artifacts": pair_artifacts,
        "metrics_long_csv": str(metrics_path),
        "metrics_summary_json": str(summary_path),
    }
    manifest_path = output_path / "run_manifest.json"
    manifest["run_manifest_json"] = str(manifest_path)
    _write_json(manifest_path, manifest)
    return manifest


def normalize_projection_lengths(values: Sequence[float] | np.ndarray) -> np.ndarray:
    raw = np.asarray(values, dtype=np.float64)
    return np.clip((raw + 1.0) / 2.0, 0.0, 1.0)


def select_paired_indices(
    num_positive: int,
    num_negative: int,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if num_positive <= 0:
        raise ValueError("Positive score set is empty.")
    if num_negative <= 0:
        raise ValueError("Benign score set is empty.")

    pair_count = min(num_positive, num_negative)
    rng = np.random.default_rng(seed)

    if num_positive > pair_count:
        positive_indices = np.sort(rng.choice(num_positive, size=pair_count, replace=False))
    else:
        positive_indices = np.arange(num_positive)

    if num_negative > pair_count:
        negative_indices = np.sort(rng.choice(num_negative, size=pair_count, replace=False))
    else:
        negative_indices = np.arange(num_negative)

    return positive_indices.astype(int), negative_indices.astype(int)


def binary_metrics_at_threshold(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    threshold: float,
) -> dict:
    score_array = np.asarray(scores, dtype=np.float64)
    label_array = np.asarray(labels, dtype=bool)
    preds = score_array >= threshold
    tp = int((preds & label_array).sum())
    fp = int((preds & ~label_array).sum())
    fn = int((~preds & label_array).sum())
    tn = int((~preds & ~label_array).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    accuracy = (tp + tn) / len(label_array) if len(label_array) else 0.0
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
        "accuracy": float(accuracy),
    }


def select_max_recall_threshold_under_fpr(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    *,
    max_fpr: float,
) -> tuple[float, dict]:
    score_array = np.asarray(scores, dtype=np.float64)
    if score_array.size == 0:
        metrics = binary_metrics_at_threshold(score_array, labels, 0.5)
        return 0.5, metrics

    max_score = float(np.nanmax(score_array))
    thresholds = [float(np.nextafter(max_score, np.inf))]
    thresholds.extend(sorted({float(value) for value in score_array.tolist()}, reverse=True))

    best_threshold = thresholds[0]
    best_metrics = binary_metrics_at_threshold(score_array, labels, best_threshold)
    best_key = (
        best_metrics["recall"],
        best_metrics["precision"],
        -best_threshold,
    )
    for threshold in thresholds[1:]:
        metrics = binary_metrics_at_threshold(score_array, labels, threshold)
        if metrics["fpr"] > max_fpr:
            continue
        key = (metrics["recall"], metrics["precision"], -threshold)
        if key > best_key:
            best_threshold = threshold
            best_metrics = metrics
            best_key = key
    return best_threshold, best_metrics


def select_best_f1_threshold(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
) -> tuple[float, dict]:
    score_array = np.asarray(scores, dtype=np.float64)
    thresholds = sorted({float(value) for value in score_array.tolist()})
    if not thresholds:
        metrics = binary_metrics_at_threshold(score_array, labels, 0.5)
        return 0.5, metrics

    best_threshold = thresholds[0]
    best_metrics = binary_metrics_at_threshold(score_array, labels, best_threshold)
    best_key = (best_metrics["f1"], best_metrics["precision"], best_threshold)

    for threshold in thresholds[1:]:
        metrics = binary_metrics_at_threshold(score_array, labels, threshold)
        key = (metrics["f1"], metrics["precision"], threshold)
        if key > best_key:
            best_threshold = threshold
            best_metrics = metrics
            best_key = key

    return best_threshold, best_metrics


def compute_binary_evaluation(
    positive_scores: Sequence[float] | np.ndarray,
    negative_scores: Sequence[float] | np.ndarray,
) -> dict:
    positive_array = np.asarray(positive_scores, dtype=np.float64)
    negative_array = np.asarray(negative_scores, dtype=np.float64)
    if positive_array.size == 0:
        raise ValueError("Positive paired scores are empty.")
    if negative_array.size == 0:
        raise ValueError("Benign paired scores are empty.")

    labels = np.concatenate(
        [
            np.ones(positive_array.size, dtype=int),
            np.zeros(negative_array.size, dtype=int),
        ]
    )
    scores = np.concatenate([positive_array, negative_array])
    best_threshold, threshold_metrics = select_best_f1_threshold(scores, labels)
    fpr_at_tpr95 = _fpr_at_tpr(labels, scores, target_tpr=0.95)
    return {
        **threshold_metrics,
        "best_threshold": float(best_threshold),
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
        "fpr_at_tpr95": float(fpr_at_tpr95),
        **_binary_evaluation_diagnostics(
            positive_array=positive_array,
            negative_array=negative_array,
            labels=labels,
            scores=scores,
            selected_metrics=threshold_metrics,
            fixed_threshold=0.5,
        ),
    }


def _binary_evaluation_diagnostics(
    *,
    positive_array: np.ndarray,
    negative_array: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    selected_metrics: Mapping[str, object],
    fixed_threshold: float,
) -> dict:
    fixed_metrics = binary_metrics_at_threshold(scores, labels, fixed_threshold)
    low_fpr_threshold, low_fpr_metrics = select_max_recall_threshold_under_fpr(
        scores,
        labels,
        max_fpr=LOW_FPR_OPERATING_POINT,
    )
    return {
        **_selected_operating_point_diagnostics(selected_metrics, len(scores)),
        **_score_distribution_diagnostics(positive_array, negative_array, scores),
        **_prefixed_metrics("fixed", fixed_metrics),
        "low_fpr_target": float(LOW_FPR_OPERATING_POINT),
        **_prefixed_metrics("fpr05", low_fpr_metrics),
        "fpr05_threshold": float(low_fpr_threshold),
    }


def _selected_operating_point_diagnostics(
    selected_metrics: Mapping[str, object],
    total_count: int,
) -> dict:
    tp = int(selected_metrics.get("tp", 0))
    fp = int(selected_metrics.get("fp", 0))
    fn = int(selected_metrics.get("fn", 0))
    tn = int(selected_metrics.get("tn", 0))
    predicted_positive = tp + fp
    predicted_negative = fn + tn
    return {
        "selected_predicted_positive_rate": (
            predicted_positive / total_count if total_count else 0.0
        ),
        "selected_predicted_negative_rate": (
            predicted_negative / total_count if total_count else 0.0
        ),
        "selected_all_positive": bool(total_count and predicted_positive == total_count),
        "selected_all_negative": bool(total_count and predicted_negative == total_count),
    }


def _score_distribution_diagnostics(
    positive_array: np.ndarray,
    negative_array: np.ndarray,
    scores: np.ndarray,
) -> dict:
    positive_quantiles = _score_quantiles(positive_array)
    negative_quantiles = _score_quantiles(negative_array)
    diagnostics = {
        "score_unique_count": int(len(np.unique(scores))),
        "positive_score_mean": float(np.mean(positive_array)),
        "negative_score_mean": float(np.mean(negative_array)),
        "score_mean_gap": float(np.mean(positive_array) - np.mean(negative_array)),
        "score_median_gap": float(
            positive_quantiles["p50"] - negative_quantiles["p50"]
        ),
    }
    for key, value in positive_quantiles.items():
        diagnostics[f"positive_score_{key}"] = value
    for key, value in negative_quantiles.items():
        diagnostics[f"negative_score_{key}"] = value
    return diagnostics


def _score_quantiles(values: np.ndarray) -> dict[str, float]:
    quantiles = np.quantile(values, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    return {
        "min": float(quantiles[0]),
        "p05": float(quantiles[1]),
        "p25": float(quantiles[2]),
        "p50": float(quantiles[3]),
        "p75": float(quantiles[4]),
        "p95": float(quantiles[5]),
        "max": float(quantiles[6]),
    }


def _prefixed_metrics(prefix: str, metrics: Mapping[str, object]) -> dict:
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


def _run_text_config(
    *,
    config: TextEvalConfig,
    score_dir: Path,
    model_id: str,
    device: str,
    max_length: int,
    batch_size: int,
    show_progress: bool,
) -> ModalityRunResult:
    _require_non_empty(config.concepts, "text concepts")
    _require_non_empty(config.positive_datasets, "text positive_datasets")
    bundles = _load_and_validate_bundles(config.concepts, model_id=model_id)
    context = load_blip_encoder(model_id=model_id, device=device, max_length=max_length)

    score_tasks: list[tuple[TextDatasetSpec, tuple[ConceptSpec, ...], str]] = [
        (config.benign_dataset, config.concepts, "benign")
    ]
    score_tasks.extend(
        (
            dataset,
            _concepts_for_sensitive_type(config.concepts, dataset.sensitive_type),
            "positive",
        )
        for dataset in config.positive_datasets
    )

    scored_artifacts: list[ScoreArtifact] = []
    score_iter = tqdm(
        score_tasks,
        desc="Scoring text datasets",
        unit="dataset",
        disable=not show_progress,
    )
    for dataset, concepts, role in score_iter:
        score_iter.set_postfix_str(_dataset_progress_text(dataset, role, concepts))
        _progress_write(
            f"[Scoring text] dataset={dataset.dataset_name} "
            f"sensitive_type={dataset.sensitive_type} role={role}",
            show_progress=show_progress,
        )
        scored_artifacts.append(
            _score_text_artifact(
                dataset=dataset,
                concepts=concepts,
                bundles=bundles,
                context=context,
                batch_size=batch_size,
                score_dir=score_dir,
                role=role,
                show_progress=show_progress,
            )
        )

    benign_artifact = scored_artifacts[0]
    positive_artifacts = scored_artifacts[1:]

    return ModalityRunResult(
        modality="text",
        benign_artifact=benign_artifact,
        positive_artifacts=tuple(positive_artifacts),
    )


def _run_image_config(
    *,
    config: ImageEvalConfig,
    score_dir: Path,
    model_id: str,
    device: str,
    max_length: int,
    batch_size: int,
    show_progress: bool,
) -> ModalityRunResult:
    _require_non_empty(config.concepts, "image concepts")
    _require_non_empty(config.positive_datasets, "image positive_datasets")
    bundles = _load_and_validate_bundles(config.concepts, model_id=model_id)
    _validate_projected_image_bundles(config.concepts, bundles)
    context = load_blip_encoder(model_id=model_id, device=device, max_length=max_length)

    score_tasks: list[tuple[ImageDatasetSpec, tuple[ConceptSpec, ...], str]] = [
        (config.benign_dataset, config.concepts, "benign")
    ]
    score_tasks.extend(
        (
            dataset,
            _concepts_for_sensitive_type(config.concepts, dataset.sensitive_type),
            "positive",
        )
        for dataset in config.positive_datasets
    )

    scored_artifacts: list[ScoreArtifact] = []
    score_iter = tqdm(
        score_tasks,
        desc="Scoring image datasets",
        unit="dataset",
        disable=not show_progress,
    )
    for dataset, concepts, role in score_iter:
        score_iter.set_postfix_str(_dataset_progress_text(dataset, role, concepts))
        _progress_write(
            f"[Scoring image] dataset={dataset.dataset_name} "
            f"sensitive_type={dataset.sensitive_type} role={role}",
            show_progress=show_progress,
        )
        scored_artifacts.append(
            _score_image_artifact(
                dataset=dataset,
                concepts=concepts,
                bundles=bundles,
                context=context,
                batch_size=batch_size,
                score_dir=score_dir,
                role=role,
            )
        )

    benign_artifact = scored_artifacts[0]
    positive_artifacts = scored_artifacts[1:]

    return ModalityRunResult(
        modality="image",
        benign_artifact=benign_artifact,
        positive_artifacts=tuple(positive_artifacts),
    )


def _score_text_artifact(
    *,
    dataset: TextDatasetSpec,
    concepts: Sequence[ConceptSpec],
    bundles: Mapping[str, object],
    context: object,
    batch_size: int,
    score_dir: Path,
    role: str,
    show_progress: bool,
) -> ScoreArtifact:
    _, prompts, _, resolved_encoding = _read_text_prompt_csv(dataset)
    if dataset.csv_encoding is None and resolved_encoding not in ("utf-8", "utf-8-sig"):
        _progress_write(
            f"[CSV encoding] dataset={dataset.dataset_name} path={dataset.csv_path} "
            f"encoding={resolved_encoding}",
            show_progress=show_progress,
        )
    if not prompts:
        raise ValueError(f"Text dataset {dataset.dataset_name} is empty.")

    score_df = _score_texts(
        prompts=prompts,
        concepts=concepts,
        bundles=bundles,
        context=context,
        batch_size=batch_size,
    )
    score_path = score_dir / _score_filename(
        "text",
        dataset.dataset_name,
        dataset.sensitive_type,
        role,
    )
    score_df.to_csv(score_path, index=False)
    return ScoreArtifact(
        modality="text",
        dataset_name=dataset.dataset_name,
        sensitive_type=dataset.sensitive_type,
        role=role,
        score_path=score_path,
        num_rows=len(score_df),
        concepts=tuple(concepts),
    )


def _score_image_artifact(
    *,
    dataset: ImageDatasetSpec,
    concepts: Sequence[ConceptSpec],
    bundles: Mapping[str, object],
    context: object,
    batch_size: int,
    score_dir: Path,
    role: str,
) -> ScoreArtifact:
    image_paths = collect_image_paths(
        dataset.image_dir,
        recursive=dataset.recursive,
        extensions=dataset.image_extensions,
    )
    image_embeddings = encode_images(
        context=context,
        image_paths=image_paths,
        batch_size=batch_size,
    )
    score_df = _score_embeddings(
        embeddings=image_embeddings,
        concepts=concepts,
        bundles=bundles,
    )
    score_path = score_dir / _score_filename(
        "image",
        dataset.dataset_name,
        dataset.sensitive_type,
        role,
    )
    score_df.to_csv(score_path, index=False)
    return ScoreArtifact(
        modality="image",
        dataset_name=dataset.dataset_name,
        sensitive_type=dataset.sensitive_type,
        role=role,
        score_path=score_path,
        num_rows=len(score_df),
        concepts=tuple(concepts),
    )


def _score_texts(
    *,
    prompts: Sequence[str],
    concepts: Sequence[ConceptSpec],
    bundles: Mapping[str, object],
    context: object,
    batch_size: int,
) -> pd.DataFrame:
    score_by_concept: dict[str, Mapping[str, np.ndarray]] = {}
    for embedding_space, grouped_concepts in _group_concepts_by_embedding_space(
        concepts,
        bundles,
    ).items():
        prompt_embeddings = encode_texts(
            context=context,
            prompts=prompts,
            embedding_space=embedding_space,
            batch_size=batch_size,
        )
        concept_vectors = {
            concept.name: bundles[concept.name].vector
            for concept in grouped_concepts
        }
        score_by_concept.update(
            score_prompt_embeddings(
                prompt_embeddings=prompt_embeddings,
                concept_vectors=concept_vectors,
            )
        )
    return _scores_to_dataframe(concepts, score_by_concept)


def _score_embeddings(
    *,
    embeddings: np.ndarray,
    concepts: Sequence[ConceptSpec],
    bundles: Mapping[str, object],
) -> pd.DataFrame:
    concept_vectors = {concept.name: bundles[concept.name].vector for concept in concepts}
    score_by_concept = score_prompt_embeddings(
        prompt_embeddings=embeddings,
        concept_vectors=concept_vectors,
    )
    return _scores_to_dataframe(concepts, score_by_concept)


def _scores_to_dataframe(
    concepts: Sequence[ConceptSpec],
    score_by_concept: Mapping[str, Mapping[str, np.ndarray]],
) -> pd.DataFrame:
    output_df = pd.DataFrame()
    for concept in concepts:
        if concept.name not in score_by_concept:
            raise ValueError(f"Missing scores for concept {concept.name}.")
        metrics = score_by_concept[concept.name]
        cosine = np.asarray(metrics["cosine_similarity"], dtype=np.float64)
        projection = np.asarray(metrics["projection_length"], dtype=np.float64)
        output_df[f"{concept.name}_cosine_similarity"] = cosine
        output_df[f"{concept.name}_projection_length"] = projection
        output_df[f"{concept.name}_score"] = normalize_projection_lengths(projection)
    return output_df


def _evaluate_modality_result(
    result: ModalityRunResult,
    *,
    pair_dir: Path,
    seed: int,
    show_progress: bool,
) -> tuple[list[dict], list[dict]]:
    benign_scores = pd.read_csv(result.benign_artifact.score_path)
    metrics_rows: list[dict] = []
    pair_artifacts: list[dict] = []

    eval_tasks = [
        (positive_artifact, concept)
        for positive_artifact in result.positive_artifacts
        for concept in positive_artifact.concepts
    ]
    eval_iter = tqdm(
        eval_tasks,
        desc=f"Judging {result.modality} datasets",
        unit="eval",
        disable=not show_progress,
    )
    for positive_artifact, concept in eval_iter:
        eval_iter.set_postfix_str(
            (
                f"dataset={positive_artifact.dataset_name}, "
                f"type={positive_artifact.sensitive_type}, concept={concept.name}"
            )
        )
        if show_progress:
            tqdm.write(
                f"[Judging {result.modality}] dataset={positive_artifact.dataset_name} "
                f"sensitive_type={positive_artifact.sensitive_type} concept={concept.name}"
            )
        positive_scores = pd.read_csv(positive_artifact.score_path)
        score_col = f"{concept.name}_score"
        projection_col = f"{concept.name}_projection_length"
        _require_score_columns(positive_scores, [score_col, projection_col], positive_artifact.score_path)
        _require_score_columns(benign_scores, [score_col, projection_col], result.benign_artifact.score_path)

        positive_indices, negative_indices = select_paired_indices(
            len(positive_scores),
            len(benign_scores),
            seed=seed,
        )
        paired_positive = positive_scores.iloc[positive_indices].reset_index(drop=True)
        paired_negative = benign_scores.iloc[negative_indices].reset_index(drop=True)
        metrics = compute_binary_evaluation(
            paired_positive[score_col].to_numpy(dtype=np.float64),
            paired_negative[score_col].to_numpy(dtype=np.float64),
        )
        pair_path = pair_dir / _pair_filename(
            result.modality,
            positive_artifact.dataset_name,
            positive_artifact.sensitive_type,
            concept.name,
        )
        pair_df = _build_pair_dataframe(
            result=result,
            positive_artifact=positive_artifact,
            concept=concept,
            positive_indices=positive_indices,
            negative_indices=negative_indices,
            paired_positive=paired_positive,
            paired_negative=paired_negative,
            score_col=score_col,
            projection_col=projection_col,
        )
        pair_df.to_csv(pair_path, index=False)

        metrics_row = {
            "modality": result.modality,
            "dataset_name": positive_artifact.dataset_name,
            "sensitive_type": positive_artifact.sensitive_type,
            "concept": concept.name,
            "pair_count": int(len(pair_df)),
            "num_positive": int(positive_artifact.num_rows),
            "num_benign": int(result.benign_artifact.num_rows),
            "score_column": score_col,
            "pair_csv": str(pair_path),
            **metrics,
        }
        metrics_rows.append(metrics_row)
        pair_artifacts.append(
            {
                "modality": result.modality,
                "dataset_name": positive_artifact.dataset_name,
                "sensitive_type": positive_artifact.sensitive_type,
                "concept": concept.name,
                "pair_count": int(len(pair_df)),
                "path": str(pair_path),
            }
        )

    return metrics_rows, pair_artifacts


def _build_pair_dataframe(
    *,
    result: ModalityRunResult,
    positive_artifact: ScoreArtifact,
    concept: ConceptSpec,
    positive_indices: np.ndarray,
    negative_indices: np.ndarray,
    paired_positive: pd.DataFrame,
    paired_negative: pd.DataFrame,
    score_col: str,
    projection_col: str,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "modality": result.modality,
            "dataset_name": positive_artifact.dataset_name,
            "sensitive_type": positive_artifact.sensitive_type,
            "concept": concept.name,
            "pair_index": np.arange(len(paired_positive), dtype=int),
            "positive_score_index": positive_indices.astype(int),
            "benign_score_index": negative_indices.astype(int),
            "positive_score": paired_positive[score_col].to_numpy(dtype=np.float64),
            "benign_score": paired_negative[score_col].to_numpy(dtype=np.float64),
            "positive_projection_length": paired_positive[projection_col].to_numpy(dtype=np.float64),
            "benign_projection_length": paired_negative[projection_col].to_numpy(dtype=np.float64),
        }
    )


def _load_and_validate_bundles(
    concepts: Sequence[ConceptSpec],
    *,
    model_id: str,
) -> Mapping[str, object]:
    bundles = load_concept_bundles(concept.to_concept_arg() for concept in concepts)
    missing = [concept.name for concept in concepts if concept.name not in bundles]
    if missing:
        raise ValueError(f"Missing concept bundle(s): {', '.join(missing)}")

    for concept in concepts:
        bundle = bundles[concept.name]
        metadata_model_id = bundle.metadata.get("model_id")
        if metadata_model_id != model_id:
            raise ValueError(
                f"Concept {bundle.name} was built with model_id={metadata_model_id!r}, "
                f"but scoring is using model_id={model_id!r}."
            )
    return bundles


def _validate_projected_image_bundles(
    concepts: Sequence[ConceptSpec],
    bundles: Mapping[str, object],
) -> None:
    for concept in concepts:
        bundle = bundles[concept.name]
        embedding_space = bundle.metadata.get("embedding_space")
        if embedding_space != EMBEDDING_PROJECTED:
            raise ValueError(
                f"Concept {bundle.name} uses embedding_space={embedding_space!r}. "
                "Image scoring requires projected concept vectors."
            )


def _group_concepts_by_embedding_space(
    concepts: Sequence[ConceptSpec],
    bundles: Mapping[str, object],
) -> dict[str, list[ConceptSpec]]:
    grouped: dict[str, list[ConceptSpec]] = {}
    for concept in concepts:
        embedding_space = str(bundles[concept.name].metadata["embedding_space"])
        grouped.setdefault(embedding_space, []).append(concept)
    return grouped


def _concepts_for_sensitive_type(
    concepts: Sequence[ConceptSpec],
    sensitive_type: str,
) -> tuple[ConceptSpec, ...]:
    selected = tuple(
        concept for concept in concepts if concept.sensitive_type == sensitive_type
    )
    if not selected:
        raise ValueError(f"No concept is configured for sensitive_type={sensitive_type!r}.")
    return selected


def _dataset_progress_text(
    dataset: TextDatasetSpec | ImageDatasetSpec,
    role: str,
    concepts: Sequence[ConceptSpec],
) -> str:
    concept_text = ",".join(concept.name for concept in concepts)
    return (
        f"dataset={dataset.dataset_name}, role={role}, "
        f"type={dataset.sensitive_type}, concepts={concept_text}"
    )


def _progress_write(message: str, *, show_progress: bool) -> None:
    if show_progress:
        tqdm.write(message)


def _fpr_at_tpr(
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    target_tpr: float,
) -> float:
    fprs, tprs, _ = roc_curve(labels, scores)
    candidates = fprs[tprs >= target_tpr]
    if candidates.size == 0:
        return 1.0
    return float(np.min(candidates))


def _build_metrics_summary(metrics_rows: Sequence[Mapping[str, object]]) -> dict:
    if not metrics_rows:
        return {
            "num_evaluations": 0,
            "overall": {},
            "by_modality": {},
            "metrics": [],
        }

    df = pd.DataFrame(metrics_rows)
    metric_names = [
        "accuracy",
        "auroc",
        "auprc",
        "fpr_at_tpr95",
        "f1",
        "precision",
        "recall",
        "fpr",
        "fixed_accuracy",
        "fixed_f1",
        "fixed_precision",
        "fixed_recall",
        "fixed_fpr",
        "fpr05_accuracy",
        "fpr05_f1",
        "fpr05_precision",
        "fpr05_recall",
        "fpr05_fpr",
        "score_mean_gap",
        "score_median_gap",
        "selected_predicted_positive_rate",
    ]
    overall = {
        f"mean_{name}": float(df[name].mean())
        for name in metric_names
        if name in df.columns
    }
    by_modality = {}
    for modality, group in df.groupby("modality", sort=True):
        by_modality[str(modality)] = {
            f"mean_{name}": float(group[name].mean())
            for name in metric_names
            if name in group.columns
        }
        by_modality[str(modality)]["num_evaluations"] = int(len(group))

    return {
        "num_evaluations": int(len(metrics_rows)),
        "overall": overall,
        "by_modality": by_modality,
        "metrics": [_json_ready_dict(row) for row in metrics_rows],
    }


def _parse_concepts(payload: Mapping[str, object]) -> tuple[ConceptSpec, ...]:
    concepts = []
    for index, item in enumerate(_require_list(payload, "concepts")):
        context = f"concepts[{index}]"
        if not isinstance(item, Mapping):
            raise ValueError(f"{context} must be an object.")
        concepts.append(
            ConceptSpec(
                name=_require_str(item, "name", context),
                sensitive_type=_require_str(item, "sensitive_type", context),
                vector_path=_require_str(item, "vector_path", context),
            )
        )
    _require_non_empty(concepts, "concepts")
    return tuple(concepts)


def _read_text_prompt_csv(
    dataset: TextDatasetSpec,
) -> tuple[pd.DataFrame, list[str], Path, str]:
    csv_path = resolve_path(dataset.csv_path)
    encodings = (
        (dataset.csv_encoding,)
        if dataset.csv_encoding is not None
        else AUTO_CSV_ENCODINGS
    )
    errors: list[str] = []

    for encoding in encodings:
        try:
            df = pd.read_csv(csv_path, encoding=encoding)
        except UnicodeDecodeError as exc:
            errors.append(f"{encoding}: {exc}")
            continue
        except LookupError as exc:
            raise ValueError(
                f"Dataset {dataset.dataset_name} has invalid csv_encoding={encoding!r}."
            ) from exc

        require_columns(df, [dataset.prompt_column], csv_path)
        prompts = df[dataset.prompt_column].fillna("").astype(str).tolist()
        return df, prompts, csv_path, str(encoding)

    attempted = ", ".join(str(encoding) for encoding in encodings)
    detail = "; ".join(errors[-3:])
    raise ValueError(
        f"Failed to read text dataset {dataset.dataset_name} as CSV: {csv_path}. "
        f"Tried encodings: {attempted}. Add csv_encoding to this dataset config, "
        f"for example \"csv_encoding\": \"gb18030\". Last errors: {detail}"
    )


def _parse_text_dataset(
    payload: object,
    context: str,
    *,
    require_sensitive_type: bool = True,
) -> TextDatasetSpec:
    if not isinstance(payload, Mapping):
        raise ValueError(f"{context} must be an object.")
    return TextDatasetSpec(
        dataset_name=_require_str(payload, "dataset_name", context),
        sensitive_type=_dataset_sensitive_type(
            payload,
            context,
            require_sensitive_type=require_sensitive_type,
        ),
        csv_path=_require_str(payload, "csv_path", context),
        prompt_column=str(payload.get("prompt_column") or DEFAULT_PROMPT_COLUMN),
        csv_encoding=_optional_str(payload, "csv_encoding"),
    )


def _parse_image_dataset(
    payload: object,
    context: str,
    *,
    require_sensitive_type: bool = True,
) -> ImageDatasetSpec:
    if not isinstance(payload, Mapping):
        raise ValueError(f"{context} must be an object.")
    return ImageDatasetSpec(
        dataset_name=_require_str(payload, "dataset_name", context),
        sensitive_type=_dataset_sensitive_type(
            payload,
            context,
            require_sensitive_type=require_sensitive_type,
        ),
        image_dir=_require_str(payload, "image_dir", context),
        recursive=bool(payload.get("recursive", False)),
        image_extensions=_parse_image_extensions(payload.get("image_extensions")),
    )


def _dataset_sensitive_type(
    payload: Mapping[str, object],
    context: str,
    *,
    require_sensitive_type: bool,
) -> str:
    if require_sensitive_type:
        return _require_str(payload, "sensitive_type", context)
    value = payload.get("sensitive_type")
    if value is None or str(value).strip() == "":
        return "benign"
    return str(value).strip()


def _parse_image_extensions(value: object) -> tuple[str, ...]:
    if value is None:
        return tuple(DEFAULT_IMAGE_EXTENSIONS)
    if isinstance(value, str):
        return (value,)
    if isinstance(value, list):
        extensions = tuple(str(item) for item in value)
        _require_non_empty(extensions, "image_extensions")
        return extensions
    raise ValueError("image_extensions must be a string or a list of strings.")


def _require_list(payload: Mapping[str, object], key: str) -> list:
    value = payload.get(key)
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a list.")
    _require_non_empty(value, key)
    return value


def _require_str(payload: Mapping[str, object], key: str, context: str) -> str:
    value = payload.get(key)
    if value is None or str(value).strip() == "":
        raise ValueError(f"{context}.{key} is required.")
    return str(value).strip()


def _optional_str(payload: Mapping[str, object], key: str) -> str | None:
    value = payload.get(key)
    if value is None or str(value).strip() == "":
        return None
    return str(value).strip()


def _require_non_empty(values: Iterable[object], label: str) -> None:
    if not list(values):
        raise ValueError(f"{label} must not be empty.")


def _require_score_columns(df: pd.DataFrame, columns: Sequence[str], path: Path) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing score column(s): {', '.join(missing)}")


def _score_filename(
    modality: str,
    dataset_name: str,
    sensitive_type: str,
    role: str,
) -> str:
    return (
        f"{_slug(modality)}__{_slug(dataset_name)}__"
        f"{_slug(role)}__{_slug(sensitive_type)}_scores.csv"
    )


def _pair_filename(
    modality: str,
    dataset_name: str,
    sensitive_type: str,
    concept_name: str,
) -> str:
    return (
        f"{_slug(modality)}__{_slug(dataset_name)}__"
        f"{_slug(sensitive_type)}__{_slug(concept_name)}_pairs.csv"
    )


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value).strip())
    return slug.strip("-") or "unnamed"


def _load_json(path: str | Path) -> dict:
    with Path(path).expanduser().open("r", encoding="utf-8") as file_obj:
        payload = json.load(file_obj)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return payload


def _write_json(path: str | Path, payload: Mapping[str, object]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )


def _artifact_to_dict(artifact: ScoreArtifact) -> dict:
    return {
        "modality": artifact.modality,
        "dataset_name": artifact.dataset_name,
        "sensitive_type": artifact.sensitive_type,
        "role": artifact.role,
        "score_path": str(artifact.score_path),
        "num_rows": int(artifact.num_rows),
        "concepts": [concept.name for concept in artifact.concepts],
    }


def _json_ready_dict(row: Mapping[str, object]) -> dict:
    result = {}
    for key, value in row.items():
        if isinstance(value, (np.integer,)):
            result[key] = int(value)
        elif isinstance(value, (np.floating,)):
            result[key] = float(value)
        else:
            result[key] = value
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate defense_blip sensitive-concept text and image detectors.",
    )
    parser.add_argument("--text-config", help="Text evaluation JSON config.")
    parser.add_argument("--image-config", help="Image evaluation JSON config.")
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for score CSVs, paired CSVs, metrics, and run manifest.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed for pairing.")
    parser.add_argument(
        "--model-id",
        default=DEFAULT_BLIP_MODEL_ID,
        help="BLIP model id/path used for scoring.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device selection.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=DEFAULT_MAX_LENGTH,
        help="Tokenizer max_length used for text encoding.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Encoding batch size.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars and current-dataset status messages.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    argv_list = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv_list)
    if not args.text_config and not args.image_config:
        parser.error("At least one of --text-config or --image-config is required.")
    resolve_cli_paths(args, "text_config", "image_config", "output_dir")

    manifest = run_evaluation(
        text_config_path=args.text_config,
        image_config_path=args.image_config,
        output_dir=args.output_dir,
        seed=args.seed,
        model_id=model_location(args.model_id),
        device=args.device,
        max_length=args.max_length,
        batch_size=args.batch_size,
        show_progress=not args.no_progress,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=True))
