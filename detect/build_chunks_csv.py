"""Build minimal CCAT chunks.csv files from an ordered prompt CSV."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project import resolve_cli_paths

CHUNK_CSV_COLUMNS = ["pair_index", "prev_row_index", "next_row_index", "target_switch"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate the minimal chunks.csv metadata required by detect from an "
            "ordered raw prompt CSV."
        ),
    )
    parser.add_argument("--input-csv", required=True, help="Ordered raw prompt CSV path")
    parser.add_argument("--output-csv", required=True, help="Output chunks.csv path")
    parser.add_argument(
        "--user-column",
        default="user_name",
        help="User/target column used to mark target_switch",
    )
    return parser.parse_args(argv)


def build_chunks_frame(input_csv: str | Path, user_column: str = "user_name") -> pd.DataFrame:
    prompt_df = pd.read_csv(input_csv, encoding="utf-8-sig")
    if user_column not in prompt_df.columns:
        raise ValueError(f"Input CSV must contain '{user_column}' column")

    users = prompt_df[user_column].fillna("").astype(str).tolist()
    rows = []
    for pair_index, (prev_user, next_user) in enumerate(zip(users, users[1:])):
        rows.append(
            {
                "pair_index": pair_index,
                "prev_row_index": pair_index,
                "next_row_index": pair_index + 1,
                "target_switch": prev_user != next_user,
            }
        )
    return pd.DataFrame(rows, columns=CHUNK_CSV_COLUMNS)


def write_chunks_csv(frame: pd.DataFrame, output_csv: str | Path) -> None:
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    resolve_cli_paths(args, "input_csv", "output_csv")
    frame = build_chunks_frame(args.input_csv, user_column=args.user_column)
    write_chunks_csv(frame, args.output_csv)
    print(f"Wrote {len(frame)} chunk pairs to {Path(args.output_csv)}")


if __name__ == "__main__":
    main()
