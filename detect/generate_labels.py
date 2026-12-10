"""Generate session-level CCAT label CSV files from dataset specs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project import project_path
if __package__:
    from .data import load_chunk_csv, load_dataset_specs, parse_label
else:
    from data import load_chunk_csv, load_dataset_specs, parse_label


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate session-level labels.csv for CCAT training.",
    )
    parser.add_argument("--dataset-specs", required=True, help="Dataset spec JSON path")
    parser.add_argument("--output-csv", required=True, help="Output labels.csv path")
    parser.add_argument(
        "--dataset-label",
        action="append",
        default=[],
        metavar="DATASET=LABEL",
        help=(
            "Assign one dataset label. LABEL supports attack/benign or 1/0. "
            "Repeat for multiple datasets."
        ),
    )
    parser.add_argument(
        "--default-label",
        help="Label used for datasets not listed by --dataset-label.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    specs = load_dataset_specs(args.dataset_specs)
    label_by_dataset = parse_dataset_labels(args.dataset_label)
    default_label = None if args.default_label is None else normalize_label(args.default_label)

    rows = []
    for spec in specs:
        label = label_by_dataset.get(spec.dataset, default_label)
        if label is None:
            raise ValueError(
                f"Missing label for dataset={spec.dataset!r}; "
                "pass --dataset-label DATASET=LABEL or --default-label LABEL."
            )
        session_count = count_sessions(spec.chunk_csv)
        for session_id in range(session_count):
            rows.append(
                {
                    "dataset": spec.dataset,
                    "session_id": session_id,
                    "label": label,
                }
            )

    output_csv = project_path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", "session_id", "label"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} labels to {output_csv}")


def parse_dataset_labels(values: list[str]) -> dict[str, str]:
    labels: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(
                f"Invalid --dataset-label {value!r}; expected DATASET=LABEL."
            )
        dataset, raw_label = value.split("=", 1)
        dataset = dataset.strip()
        if not dataset:
            raise ValueError(f"Invalid --dataset-label {value!r}: dataset is empty.")
        if dataset in labels:
            raise ValueError(f"Duplicate --dataset-label for dataset={dataset!r}.")
        labels[dataset] = normalize_label(raw_label)
    return labels


def normalize_label(value: object) -> str:
    return "attack" if parse_label(value) == 1 else "benign"


def count_sessions(chunk_csv: str | Path) -> int:
    frame = load_chunk_csv(chunk_csv)
    return int(frame["target_switch"].sum()) + 1


if __name__ == "__main__":
    main()
