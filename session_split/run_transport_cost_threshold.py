"""Train/freeze/evaluate a threshold on the selected UOT routing score."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Mapping

import numpy as np
import pandas as pd


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from project import project_path, resolve_cli_paths

from session_split.evaluate import binary_metrics, grouped_metrics
from session_split.uot_scores import read_scored_pairs, combine_scored_frames, calibration_binding, check_binding
from parse.uot_types import add_uot_arguments


REQUIRED_CHUNK_COLUMNS = {"pair_index", "target_switch"}


@dataclass(frozen=True)
class DatasetSpec:
    dataset: str
    chunk_csv: Path
    uot_json: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate session splits using a selected UOT score threshold",
    )
    add_uot_arguments(parser)
    parser.set_defaults(routing_score="full")
    parser.add_argument("--config-json", help="Frozen training threshold configuration; never tune on test")
    parser.add_argument(
        "--dataset-specs",
        help=(
            "JSON list, or object with datasets list, containing dataset/chunk_csv/uot_json "
            "entries like examples/dataset_specs.json"
        ),
    )
    parser.add_argument("--uot-json", help="Single-dataset UOT pair JSON")
    parser.add_argument(
        "--chunks-csv",
        help="Single-dataset CSV with at least pair_index and target_switch columns",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Predict switch when selected routing_cost >= threshold; train-select if omitted",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Dataset name for grouped metrics; defaults to the UOT JSON stem",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional directory for predictions, metrics, and selected threshold JSON",
    )
    args = parser.parse_args()
    validate_args(parser, args)
    return args


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.config_json and args.threshold is not None:
        parser.error("--config-json and --threshold are mutually exclusive")
    if args.dataset_specs:
        if args.uot_json or args.chunks_csv or args.dataset:
            parser.error("--dataset-specs cannot be combined with --uot-json, --chunks-csv, or --dataset")
        return
    if not args.uot_json or not args.chunks_csv:
        parser.error("provide --dataset-specs, or provide both --uot-json and --chunks-csv")


def parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y", "t"}:
            return True
        if normalized in {"false", "0", "no", "n", "f"}:
            return False
    raise ValueError(f"Unparseable boolean value: {value!r}")


def load_uot_transport_costs(path: str | Path, *, routing_score="transport", mass_mode="uniform") -> pd.DataFrame:
    frame, _ = read_scored_pairs(path, routing_score=routing_score, mass_mode=mass_mode)
    return frame


def _resolve_existing_path(path: Path) -> Path:
    resolved = project_path(path)
    if not resolved.exists():
        raise FileNotFoundError(resolved)
    return resolved

def load_dataset_specs(path: str | Path) -> list[DatasetSpec]:
    specs_path = _resolve_existing_path(Path(path).expanduser())
    payload = json.loads(specs_path.read_text(encoding="utf-8"))
    raw_specs = payload["datasets"] if isinstance(payload, Mapping) else payload
    if not isinstance(raw_specs, list):
        raise ValueError("dataset specs must be a list or an object with a 'datasets' list")

    specs: list[DatasetSpec] = []
    for index, item in enumerate(raw_specs):
        if not isinstance(item, Mapping):
            raise ValueError(f"dataset_specs[{index}] must be an object")
        missing = {"dataset", "uot_json"}.difference(item)
        if missing:
            raise ValueError(f"dataset_specs[{index}] missing keys: {sorted(missing)}")
        raw_chunk_csv = item.get("chunk_csv", item.get("chunks_csv", item.get("stats_csv")))
        if raw_chunk_csv is None:
            raise ValueError(f"dataset_specs[{index}] missing keys: ['chunk_csv']")
        specs.append(
            DatasetSpec(
                dataset=str(item["dataset"]),
                chunk_csv=_resolve_existing_path(
                    Path(str(raw_chunk_csv)).expanduser(),
                ),
                uot_json=_resolve_existing_path(
                    Path(str(item["uot_json"])).expanduser(),
                ),
            )
        )
    return specs


def load_chunk_labels(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip()
    missing = REQUIRED_CHUNK_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")

    result = frame.copy()
    result["pair_index"] = pd.to_numeric(result["pair_index"], errors="raise").astype(int)
    if result["pair_index"].duplicated().any():
        duplicates = sorted(result.loc[result["pair_index"].duplicated(), "pair_index"].unique())
        raise ValueError(f"{path} has duplicate pair_index values: {duplicates[:10]}")

    result["target_switch"] = result["target_switch"].map(parse_bool).astype(bool)
    if "prev_row_index" not in result.columns:
        result["prev_row_index"] = result["pair_index"]
    if "next_row_index" not in result.columns:
        result["next_row_index"] = result["pair_index"] + 1

    return result[
        ["pair_index", "prev_row_index", "next_row_index", "target_switch"]
    ].sort_values("pair_index")


def build_transport_cost_frame(
    *,
    uot_json: str | Path,
    chunks_csv: str | Path,
    dataset: str | None = None,
    routing_score: str = "transport", mass_mode: str = "uniform",
) -> pd.DataFrame:
    dataset_name = dataset or Path(uot_json).stem
    costs = load_uot_transport_costs(uot_json, routing_score=routing_score, mass_mode=mass_mode)
    labels = load_chunk_labels(chunks_csv)
    if len(labels) != len(costs):
        raise ValueError("UOT pair coverage differs from label CSV")
    merged = labels.merge(costs, on="pair_index", how="left", validate="one_to_one")
    if merged["transport_cost"].isna().any():
        missing = merged.loc[merged["transport_cost"].isna(), "pair_index"].astype(int).tolist()
        raise ValueError(f"{uot_json} missing transport_cost rows for pair_index: {missing[:10]}")

    mismatched_prev = merged["prev_row_index"] != merged["prev_row_index_uot"]
    mismatched_next = merged["next_row_index"] != merged["next_row_index_uot"]
    if mismatched_prev.any() or mismatched_next.any():
        bad_pairs = merged.loc[mismatched_prev | mismatched_next, "pair_index"].astype(int).tolist()
        raise ValueError(
            "chunks.csv row indices do not match uot.json for pair_index: "
            f"{bad_pairs[:10]}"
        )

    merged = merged.drop(columns=["prev_row_index_uot", "next_row_index_uot"])
    merged.insert(0, "dataset", dataset_name)
    merged.attrs.update(costs.attrs)
    return merged.sort_values("pair_index").reset_index(drop=True)


def build_combined_transport_cost_frame(specs: list[DatasetSpec], *, routing_score="transport", mass_mode="uniform") -> pd.DataFrame:
    if not specs:
        raise ValueError("dataset specs must contain at least one dataset")
    frames = [
        build_transport_cost_frame(
            uot_json=spec.uot_json,
            chunks_csv=spec.chunk_csv,
            dataset=spec.dataset,
            routing_score=routing_score, mass_mode=mass_mode,
        )
        for spec in specs
    ]
    return combine_scored_frames(frames)


def predict_with_threshold(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    if not math.isfinite(threshold):
        raise ValueError("Threshold must be finite")
    result = df.copy()
    result["switch_score"] = result["routing_cost" if "routing_cost" in result else "transport_cost"].astype(float)
    result["predicted_switch"] = result["switch_score"] >= float(threshold)
    return result


def select_best_threshold(df: pd.DataFrame) -> tuple[float, dict]:
    column = "routing_cost" if "routing_cost" in df else "transport_cost"
    values = df[column].to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Non-finite or negative threshold scores")
    costs = np.sort(np.unique(values))
    if len(costs) == 0:
        raise ValueError("No transport_cost rows to threshold")

    epsilon = max(float(np.spacing(costs[-1])), 1e-12)
    thresholds = np.concatenate([costs, np.array([costs[-1] + epsilon])])

    best_threshold: float | None = None
    best_key: tuple[float, float, float, int] | None = None
    best_metrics = None
    target = df["target_switch"].to_numpy(dtype=bool)
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    suffix = np.r_[np.cumsum(target[order][::-1])[::-1], 0]
    positives = int(target.sum())

    for threshold in thresholds:
        position = int(np.searchsorted(sorted_values, threshold, side="left"))
        tp = int(suffix[position])
        predicted = len(values) - position
        fp, fn = predicted - tp, positives - tp
        precision = tp / predicted if predicted else 0.
        recall = tp / positives if positives else 0.
        # Preserve the original binary_metrics floating-point evaluation order
        # as well as its mathematical objective and tie-breaking rule.
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.
        key = (
            f1, recall, precision, -predicted,
        )
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = float(threshold)
            best_metrics = binary_metrics(target, values >= threshold)

    if best_threshold is None or best_metrics is None:
        raise RuntimeError("Failed to select transport_cost threshold")

    return best_threshold, {
        "selection_objective": "maximize exact F1, then recall, precision, and fewer predictions",
        "best_exact": best_metrics.to_dict(),
        "candidate_count": int(len(thresholds)),
    }


def write_json(path: str | Path, payload: dict) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    resolve_cli_paths(args, "dataset_specs", "uot_json", "chunks_csv", "config_json", "output_dir")
    if args.dataset_specs:
        specs = load_dataset_specs(args.dataset_specs)
        frame = build_combined_transport_cost_frame(specs, routing_score=args.routing_score, mass_mode=args.uot_mass_mode)
        inputs = {
            "dataset_specs": str(args.dataset_specs),
            "datasets": [
                {
                    "dataset": spec.dataset,
                    "chunk_csv": str(spec.chunk_csv),
                    "uot_json": str(spec.uot_json),
                }
                for spec in specs
            ],
        }
    else:
        frame = build_transport_cost_frame(
            uot_json=args.uot_json,
            chunks_csv=args.chunks_csv,
            dataset=args.dataset,
            routing_score=args.routing_score, mass_mode=args.uot_mass_mode,
        )
        inputs = {
            "uot_json": str(args.uot_json),
            "chunks_csv": str(args.chunks_csv),
        }

    binding = calibration_binding(frame, args.routing_score, args.uot_mass_mode)
    if args.config_json:
        frozen = json.loads(Path(args.config_json).read_text())
        check_binding(frozen, binding)
        threshold, selection = float(frozen["threshold"]), {"selection_objective": "frozen training configuration"}
    elif args.threshold is None:
        threshold, selection = select_best_threshold(frame)
    else:
        threshold = float(args.threshold)
        selection = {
            "selection_objective": "provided threshold",
            "best_exact": None,
            "candidate_count": None,
        }

    predictions = predict_with_threshold(frame, threshold)
    metrics = grouped_metrics(predictions)
    config_payload = {
        "threshold": threshold,
        "selection": selection,
        "inputs": inputs,
        "feature_config": binding,
    }

    if args.output_dir:
        output_dir = Path(args.output_dir)
        if (output_dir / "transport_cost_threshold.json").exists():
            raise ValueError("Use a new output directory to preserve completed experiments")
        output_dir.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(output_dir / "transport_cost_predictions_pair.csv", index=False)
        write_json(output_dir / "transport_cost_threshold.json", config_payload)
        write_json(output_dir / "transport_cost_metrics.json", metrics)

    print(json.dumps(config_payload, ensure_ascii=False, indent=2))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
