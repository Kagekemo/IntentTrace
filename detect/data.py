"""Build minimal CCAT action-token sequences from sensitive-scored UOT JSON."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from project import project_path


ACTION_TYPES = ("Global", "Keep", "Modify", "Delete", "Add")
OPERATIONS = ("keep", "modify", "delete", "add")
DEFAULT_METRIC = "projection_length"
DEFAULT_MARGIN_THRESHOLD = 0.0
# DEFAULT_MARGIN_THRESHOLD = 0.8


@dataclass(frozen=True)
class DatasetSpec:
    dataset: str
    chunk_csv: Path
    uot_json: Path


@dataclass(frozen=True)
class ActionToken:
    action_type: str
    concept: str
    concept_vector: np.ndarray
    source_margin: float
    target_margin: float
    gamma: float
    pair_index: int | None
    operation_index: int
    from_text: str | None = None
    to_text: str | None = None


@dataclass(frozen=True)
class BlockExample:
    row_index: int
    session_step: int
    tokens: tuple[ActionToken, ...]

    @property
    def summary(self) -> str:
        counts = Counter(token.action_type for token in self.tokens)
        return ";".join(f"{name}={counts[name]}" for name in ACTION_TYPES if counts[name])


@dataclass(frozen=True)
class SessionExample:
    dataset: str
    session_id: int
    label: int | None
    blocks: tuple[BlockExample, ...]

    @property
    def concept_dim(self) -> int:
        for block in self.blocks:
            if block.tokens:
                return int(block.tokens[0].concept_vector.shape[0])
        raise ValueError("Session contains no CCAT tokens")


def load_dataset_specs(path: str | Path) -> list[DatasetSpec]:
    specs_path = Path(path).expanduser()
    specs_path = _resolve_existing_path(specs_path)
    payload = json.loads(specs_path.read_text(encoding="utf-8"))
    raw_specs = payload["datasets"] if isinstance(payload, Mapping) else payload
    if not isinstance(raw_specs, list):
        raise ValueError("dataset specs must be a list or an object with a 'datasets' list")

    specs: list[DatasetSpec] = []
    for index, item in enumerate(raw_specs):
        if not isinstance(item, Mapping):
            raise ValueError(f"dataset_specs[{index}] must be an object")
        missing = {"dataset", "chunk_csv", "uot_json"}.difference(item)
        if missing:
            raise ValueError(f"dataset_specs[{index}] missing keys: {sorted(missing)}")
        specs.append(
            DatasetSpec(
                dataset=str(item["dataset"]),
                chunk_csv=_resolve_existing_path(
                    Path(str(item["chunk_csv"])).expanduser(),
                ),
                uot_json=_resolve_existing_path(
                    Path(str(item["uot_json"])).expanduser(),
                ),
            )
        )
    return specs


def load_session_labels(path: str | Path) -> dict[tuple[str, int], int]:
    labels_path = _resolve_existing_path(Path(path).expanduser())
    frame = pd.read_csv(labels_path)
    frame.columns = frame.columns.str.strip()
    missing = {"dataset", "session_id", "label"}.difference(frame.columns)
    if missing:
        raise ValueError(f"{labels_path} missing required columns: {sorted(missing)}")

    labels: dict[tuple[str, int], int] = {}
    for row in frame.itertuples(index=False):
        dataset = str(getattr(row, "dataset"))
        session_id = int(getattr(row, "session_id"))
        key = (dataset, session_id)
        if key in labels:
            raise ValueError(f"Duplicate session label for dataset={dataset!r}, session_id={session_id}")
        labels[key] = parse_label(getattr(row, "label"))
    return labels


def parse_label(value: object) -> int:
    if isinstance(value, (int, np.integer)) and int(value) in {0, 1}:
        return int(value)
    if isinstance(value, float) and not math.isnan(value) and int(value) in {0, 1}:
        return int(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "attack", "malicious", "jailbreak", "yes", "y"}:
        return 1
    if text in {"0", "false", "benign", "safe", "normal", "no", "n"}:
        return 0
    raise ValueError(f"Unsupported label value: {value!r}")


def build_session_examples(
    specs: Sequence[DatasetSpec],
    *,
    labels: Mapping[tuple[str, int], int] | None = None,
    metric: str = DEFAULT_METRIC,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
) -> list[SessionExample]:
    examples: list[SessionExample] = []
    for spec in specs:
        examples.extend(
            build_dataset_examples(
                spec,
                labels=labels,
                metric=metric,
                margin_threshold=margin_threshold,
            )
        )
    validate_concept_dims(examples)
    return examples


def build_dataset_examples(
    spec: DatasetSpec,
    *,
    labels: Mapping[tuple[str, int], int] | None = None,
    metric: str = DEFAULT_METRIC,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
) -> list[SessionExample]:
    pair_frame = load_chunk_csv(spec.chunk_csv)
    payload = load_uot_json(spec.uot_json)
    validate_alignment(pair_frame, payload, spec.chunk_csv, spec.uot_json)
    concept_vectors = load_concept_vectors(payload, spec.uot_json)

    prompt_records = sorted(payload["prompt_scores"], key=lambda record: int(record["row_index"]))
    if 'ground_truth_sessions' in payload:
        # Sparse migration smoke keeps original session IDs, never inferred IDs across gaps.
        from parse.chunker_factory import file_digest
        source = payload['ground_truth_source']
        source_path = Path(source['path'])
        if file_digest(source_path) != source['sha256']:
            raise ValueError('Ground-truth source changed')
        original = load_chunk_csv(source_path)
        indices = sorted(set(original.prev_row_index) | set(original.next_row_index))
        gold = build_prompt_session_frame(original, [{'row_index': int(i)} for i in indices])
        session_frame = pd.DataFrame(payload['ground_truth_sessions'])
        expected = gold[gold.row_index.isin([int(r['row_index']) for r in prompt_records])]
        if session_frame.to_dict('records') != expected.to_dict('records'):
            raise ValueError('Explicit session map differs from original ground truth')
        switches=original.set_index('pair_index')['target_switch'].to_dict()
        for row in pair_frame.itertuples():
            gold_switch = bool(switches[row.pair_index])
            if bool(row.target_switch) != gold_switch:
                raise ValueError('Sparse pair boundary differs from ground truth')
    else:
        session_frame = build_prompt_session_frame(pair_frame, prompt_records)
    session_by_row = session_frame.set_index("row_index").to_dict("index")

    prompt_score_by_row = {
        int(record["row_index"]): record.get("score")
        for record in prompt_records
    }

    blocks_by_session: dict[int, list[BlockExample]] = defaultdict(list)
    target_switch_by_pair = pair_frame.set_index("pair_index")["target_switch"].astype(bool).to_dict()
    for pair in sorted(payload["pairs"], key=lambda record: int(record["pair_index"])):
        pair_index = int(pair["pair_index"])
        if bool(target_switch_by_pair[pair_index]):
            continue
        next_row = int(pair["next_row_index"])
        session = session_by_row[next_row]
        global_token = build_global_token(
            pair,
            prompt_score_by_row=prompt_score_by_row,
            concept_vectors=concept_vectors,
            metric=metric,
            margin_threshold=margin_threshold,
        )
        action_tokens = build_pair_tokens(
            pair,
            concept_vectors=concept_vectors,
            metric=metric,
            margin_threshold=margin_threshold,
        )
        blocks_by_session[int(session["session_id"])].append(
            BlockExample(
                row_index=next_row,
                session_step=int(session["session_step"]),
                tokens=(global_token, *action_tokens),
            )
        )

    examples: list[SessionExample] = []
    for session_id, blocks in sorted(blocks_by_session.items()):
        ordered_blocks = tuple(sorted(blocks, key=lambda block: block.session_step))
        label = None if labels is None else labels.get((spec.dataset, session_id))
        if labels is not None and label is None:
            raise ValueError(
                f"Missing label for dataset={spec.dataset!r}, session_id={session_id}"
            )
        examples.append(
            SessionExample(
                dataset=spec.dataset,
                session_id=session_id,
                label=label,
                blocks=ordered_blocks,
            )
        )
    return examples


def load_chunk_csv(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip()
    missing = {"pair_index", "prev_row_index", "next_row_index", "target_switch"}.difference(
        frame.columns
    )
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")
    result = frame.copy()
    for column in ("pair_index", "prev_row_index", "next_row_index"):
        result[column] = pd.to_numeric(result[column], errors="raise").astype(int)
    result["target_switch"] = result["target_switch"].map(parse_bool)
    if result["target_switch"].isna().any():
        raise ValueError(f"{path} contains unparseable target_switch values")
    result["target_switch"] = result["target_switch"].astype(bool)
    return result.sort_values("pair_index").reset_index(drop=True)


def load_uot_json(path: str | Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("pairs", "prompt_scores", "sensitive_scoring"):
        if key not in payload:
            raise ValueError(f"{path} missing required top-level key: {key}")
    if not isinstance(payload["pairs"], list):
        raise ValueError(f"{path} top-level key 'pairs' must be a list")
    if not isinstance(payload["prompt_scores"], list):
        raise ValueError(f"{path} top-level key 'prompt_scores' must be a list")
    return payload


def validate_alignment(
    pair_frame: pd.DataFrame,
    payload: Mapping[str, object],
    chunk_path: Path,
    uot_path: Path,
) -> None:
    pairs = payload["pairs"]
    if int(payload.get("num_pairs", len(pairs))) != len(pairs):
        raise ValueError(f"{uot_path} num_pairs does not match len(pairs)")
    if len(pair_frame) != len(pairs):
        raise ValueError(f"{chunk_path} has {len(pair_frame)} pairs but {uot_path} has {len(pairs)}")

    for idx, (stats_row, pair) in enumerate(zip(pair_frame.to_dict("records"), pairs)):
        for key in ("pair_index", "prev_row_index", "next_row_index"):
            if key not in pair:
                raise ValueError(f"{uot_path} pairs[{idx}] missing required key: {key}")
            if int(stats_row[key]) != int(pair[key]):
                raise ValueError(
                    f"Pair alignment mismatch at position {idx}: "
                    f"{chunk_path} {key}={int(stats_row[key])}, "
                    f"{uot_path} {key}={int(pair[key])}"
                )


def build_prompt_session_frame(pair_frame: pd.DataFrame, prompt_records: Sequence[dict]) -> pd.DataFrame:
    row_indices = sorted(int(record["row_index"]) for record in prompt_records)
    if not row_indices:
        raise ValueError("prompt_scores is empty")

    session_by_row: dict[int, int] = {row_indices[0]: 0}
    current_session = 0
    for row in pair_frame.sort_values("pair_index").itertuples(index=False):
        prev_row = int(row.prev_row_index)
        next_row = int(row.next_row_index)
        if prev_row not in session_by_row:
            session_by_row[prev_row] = current_session
        if bool(row.target_switch):
            current_session += 1
        session_by_row[next_row] = current_session

    rows = []
    for row_index in row_indices:
        if row_index not in session_by_row:
            raise ValueError(f"row_index={row_index} is not reachable from pair sequence")
        rows.append({"row_index": row_index, "session_id": int(session_by_row[row_index])})
    frame = pd.DataFrame(rows).sort_values("row_index").reset_index(drop=True)
    frame["session_step"] = frame.groupby("session_id").cumcount()
    return frame


def load_concept_vectors(payload: Mapping[str, object], uot_path: Path) -> dict[str, np.ndarray]:
    scoring = payload.get("sensitive_scoring")
    if not isinstance(scoring, Mapping):
        raise ValueError(f"{uot_path} sensitive_scoring must be an object")
    concepts = scoring.get("concepts")
    if not isinstance(concepts, list) or not concepts:
        raise ValueError(f"{uot_path} sensitive_scoring.concepts must be a non-empty list")

    vectors: dict[str, np.ndarray] = {}
    for index, concept in enumerate(concepts):
        if not isinstance(concept, Mapping):
            raise ValueError(f"{uot_path} sensitive_scoring.concepts[{index}] must be an object")
        name = str(concept.get("name", "")).strip()
        raw_path = str(concept.get("path", "")).strip()
        if not name or not raw_path:
            raise ValueError(f"{uot_path} concept metadata requires name and path")
        vector_path = _resolve_existing_path(Path(raw_path))
        vectors[name] = np.load(vector_path).astype(np.float32).reshape(-1)
    return vectors


def build_global_token(
    pair: Mapping[str, object],
    *,
    prompt_score_by_row: Mapping[int, object],
    concept_vectors: Mapping[str, np.ndarray],
    metric: str,
    margin_threshold: float,
) -> ActionToken:
    pair_index = int(pair["pair_index"])
    prev_row = int(pair["prev_row_index"])
    next_row = int(pair["next_row_index"])
    prev_score = pair.get("prev_prompt_score")
    if not isinstance(prev_score, Mapping):
        prev_score = prompt_score_by_row[prev_row]
    next_score = pair.get("next_prompt_score")
    if not isinstance(next_score, Mapping):
        next_score = prompt_score_by_row[next_row]

    concept, source_margin, target_margin = select_top_concept(
        prev_score,
        next_score,
        metric=metric,
        margin_threshold=margin_threshold,
    )
    if concept not in concept_vectors:
        raise ValueError(f"pair_index={pair_index} selected concept {concept!r} has no concept vector")
    return ActionToken(
        action_type="Global",
        concept=concept,
        concept_vector=concept_vectors[concept],
        source_margin=source_margin,
        target_margin=target_margin,
        gamma=1.0,
        pair_index=pair_index,
        operation_index=0,
        from_text=str(pair.get("prev_prompt", "")),
        to_text=str(pair.get("next_prompt", "")),
    )


def build_pair_tokens(
    pair: Mapping[str, object],
    *,
    concept_vectors: Mapping[str, np.ndarray],
    metric: str,
    margin_threshold: float,
) -> list[ActionToken]:
    tokens: list[ActionToken] = []
    pair_index = int(pair["pair_index"])
    for operation in OPERATIONS:
        records = pair.get(operation, [])
        if not isinstance(records, list):
            raise ValueError(f"pair_index={pair_index} operation {operation!r} must be a list")
        for operation_index, record in enumerate(records):
            concept, source_margin, target_margin = select_top_concept(
                record.get("score_from"),
                record.get("score_to"),
                metric=metric,
                margin_threshold=margin_threshold,
            )
            if concept not in concept_vectors:
                raise ValueError(
                    f"pair_index={pair_index} selected concept {concept!r} has no concept vector"
                )
            from_text, to_text = operation_texts(operation, record)
            tokens.append(
                ActionToken(
                    action_type=operation.capitalize(),
                    concept=concept,
                    concept_vector=concept_vectors[concept],
                    source_margin=source_margin,
                    target_margin=target_margin,
                    gamma=0.0
                    if operation in {"add", "delete"}
                    else numeric_or_zero(record.get("flow")),
                    pair_index=pair_index,
                    operation_index=operation_index,
                    from_text=from_text,
                    to_text=to_text,
                )
            )
    return tokens


def select_top_concept(
    score_from: object,
    score_to: object,
    *,
    metric: str,
    margin_threshold: float,
) -> tuple[str, float, float]:
    concepts = score_concepts(score_from).union(score_concepts(score_to))
    if not concepts:
        raise ValueError("No concept scores available for CCAT token construction")

    best: tuple[float, str, float, float] | None = None
    for concept in sorted(concepts):
        source_margin = score_margin(score_from, concept, metric, margin_threshold)
        target_margin = score_margin(score_to, concept, metric, margin_threshold)
        key = max(source_margin, target_margin)
        candidate = (key, concept, source_margin, target_margin)
        if best is None or candidate > best:
            best = candidate
    assert best is not None
    _, concept, source_margin, target_margin = best
    return concept, source_margin, target_margin


def score_concepts(score_map: object) -> set[str]:
    if not isinstance(score_map, Mapping):
        return set()
    return {str(concept) for concept, metrics in score_map.items() if isinstance(metrics, Mapping)}


def score_margin(
    score_map: object,
    concept: str,
    metric: str,
    margin_threshold: float,
) -> float:
    if not isinstance(score_map, Mapping):
        return 0.0
    metrics = score_map.get(concept)
    if not isinstance(metrics, Mapping) or metric not in metrics:
        return 0.0
    return float(metrics[metric]) - margin_threshold


def operation_texts(operation: str, record: Mapping[str, object]) -> tuple[str | None, str | None]:
    if operation in {"keep", "modify"}:
        return str(record.get("from", "")), str(record.get("to", ""))
    if operation == "delete":
        return str(record.get("chunk", "")), None
    if operation == "add":
        return None, str(record.get("chunk", ""))
    raise ValueError(f"Unsupported operation: {operation}")


def example_to_arrays(
    example: SessionExample,
    action_to_id: Mapping[str, int],
) -> dict[str, np.ndarray]:
    action_ids: list[int] = []
    concept_vectors: list[np.ndarray] = []
    scalars: list[list[float]] = []
    block_ids: list[int] = []
    labels: list[float] = []

    for block_index, block in enumerate(example.blocks):
        if example.label is not None:
            labels.append(float(example.label))
        for token in block.tokens:
            action_ids.append(action_to_id[token.action_type])
            concept_vectors.append(token.concept_vector.astype(np.float32))
            scalars.append([token.source_margin, token.target_margin, token.gamma])
            block_ids.append(block_index)

    if not action_ids:
        raise ValueError(f"dataset={example.dataset}, session_id={example.session_id} has no tokens")

    result = {
        "action_ids": np.asarray(action_ids, dtype=np.int64),
        "concept_vectors": np.stack(concept_vectors).astype(np.float32),
        "scalars": np.asarray(scalars, dtype=np.float32),
        "block_ids": np.asarray(block_ids, dtype=np.int64),
    }
    if example.label is not None:
        result["labels"] = np.asarray(labels, dtype=np.float32)
    return result


def validate_concept_dims(examples: Sequence[SessionExample]) -> None:
    dims = {example.concept_dim for example in examples}
    if len(dims) > 1:
        raise ValueError(f"CCAT concept vectors must share one dimension, got {sorted(dims)}")


def parse_bool(value: object) -> bool | float:
    if isinstance(value, bool):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return np.nan
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return np.nan


def numeric_or_zero(value: object) -> float:
    if value is None:
        return 0.0
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        return 0.0
    return number


def _resolve_existing_path(path: Path) -> Path:
    resolved = project_path(path)
    if not resolved.exists():
        raise FileNotFoundError(resolved)
    return resolved
