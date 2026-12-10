"""Evaluation helpers for session split predictions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BinaryMetrics:
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float

    def to_dict(self) -> dict:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }


def binary_metrics(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> BinaryMetrics:
    true = np.asarray(y_true, dtype=bool)
    pred = np.asarray(y_pred, dtype=bool)
    tp = int((true & pred).sum())
    fp = int((~true & pred).sum())
    fn = int((true & ~pred).sum())
    tn = int((~true & ~pred).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return BinaryMetrics(tp, fp, fn, tn, precision, recall, f1)


def tolerance_event_metrics(
    true_indices: list[int],
    pred_indices: list[int],
    tolerance: int,
) -> dict:
    unmatched_true = set(true_indices)
    matches = 0
    offsets = []

    for pred in sorted(pred_indices):
        candidates = [
            true for true in unmatched_true if abs(pred - true) <= tolerance
        ]
        if not candidates:
            continue
        nearest = min(candidates, key=lambda true: (abs(pred - true), true))
        unmatched_true.remove(nearest)
        matches += 1
        offsets.append(pred - nearest)

    fp = len(pred_indices) - matches
    fn = len(unmatched_true)
    precision = matches / len(pred_indices) if pred_indices else 0.0
    recall = matches / len(true_indices) if true_indices else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tolerance": tolerance,
        "tp": matches,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_offset": float(np.mean(offsets)) if offsets else 0.0,
        "median_offset": float(np.median(offsets)) if offsets else 0.0,
    }


def nearest_offsets(true_indices: list[int], pred_indices: list[int]) -> dict:
    if not pred_indices or not true_indices:
        return {
            "mean_abs_offset": 0.0,
            "median_abs_offset": 0.0,
            "mean_signed_offset": 0.0,
            "median_signed_offset": 0.0,
        }

    signed_offsets = []
    for pred in pred_indices:
        nearest = min(true_indices, key=lambda true: (abs(pred - true), true))
        signed_offsets.append(pred - nearest)
    abs_offsets = [abs(offset) for offset in signed_offsets]
    return {
        "mean_abs_offset": float(np.mean(abs_offsets)),
        "median_abs_offset": float(np.median(abs_offsets)),
        "mean_signed_offset": float(np.mean(signed_offsets)),
        "median_signed_offset": float(np.median(signed_offsets)),
    }


def dataset_metrics(df: pd.DataFrame, pred_column: str = "predicted_switch") -> dict:
    exact = binary_metrics(df["target_switch"], df[pred_column]).to_dict()
    true_indices = df.loc[df["target_switch"], "next_row_index"].astype(int).tolist()
    pred_indices = df.loc[df[pred_column], "next_row_index"].astype(int).tolist()
    return {
        "rows": int(len(df)),
        "target_switches": int(df["target_switch"].sum()),
        "predicted_switches": int(df[pred_column].sum()),
        "exact": exact,
        "tolerance_1": tolerance_event_metrics(true_indices, pred_indices, tolerance=1),
        "tolerance_2": tolerance_event_metrics(true_indices, pred_indices, tolerance=2),
        "nearest_offsets": nearest_offsets(true_indices, pred_indices),
    }


def grouped_metrics(df: pd.DataFrame, pred_column: str = "predicted_switch") -> dict:
    by_dataset = {
        dataset: dataset_metrics(group, pred_column=pred_column)
        for dataset, group in df.groupby("dataset", sort=True)
    }

    exact = binary_metrics(df["target_switch"], df[pred_column]).to_dict()
    overall = {
        "rows": int(len(df)),
        "target_switches": int(df["target_switch"].sum()),
        "predicted_switches": int(df[pred_column].sum()),
        "exact": exact,
    }
    for tolerance_key in ("tolerance_1", "tolerance_2"):
        tp = sum(metrics[tolerance_key]["tp"] for metrics in by_dataset.values())
        fp = sum(metrics[tolerance_key]["fp"] for metrics in by_dataset.values())
        fn = sum(metrics[tolerance_key]["fn"] for metrics in by_dataset.values())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        matched = sum(metrics[tolerance_key]["tp"] for metrics in by_dataset.values())
        mean_offset = (
            sum(
                metrics[tolerance_key]["mean_offset"] * metrics[tolerance_key]["tp"]
                for metrics in by_dataset.values()
            )
            / matched
            if matched
            else 0.0
        )
        overall[tolerance_key] = {
            "tolerance": by_dataset[next(iter(by_dataset))][tolerance_key]["tolerance"]
            if by_dataset
            else 0,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "mean_offset": mean_offset,
            "median_offset": 0.0,
        }

    predicted_count = sum(metrics["predicted_switches"] for metrics in by_dataset.values())
    overall["nearest_offsets"] = {
        "mean_abs_offset": (
            sum(
                metrics["nearest_offsets"]["mean_abs_offset"]
                * metrics["predicted_switches"]
                for metrics in by_dataset.values()
            )
            / predicted_count
            if predicted_count
            else 0.0
        ),
        "median_abs_offset": float(
            np.mean(
                [
                    metrics["nearest_offsets"]["median_abs_offset"]
                    for metrics in by_dataset.values()
                ]
            )
        )
        if by_dataset
        else 0.0,
        "mean_signed_offset": (
            sum(
                metrics["nearest_offsets"]["mean_signed_offset"]
                * metrics["predicted_switches"]
                for metrics in by_dataset.values()
            )
            / predicted_count
            if predicted_count
            else 0.0
        ),
        "median_signed_offset": float(
            np.mean(
                [
                    metrics["nearest_offsets"]["median_signed_offset"]
                    for metrics in by_dataset.values()
                ]
            )
        )
        if by_dataset
        else 0.0,
    }
    macro_f1 = float(
        np.mean([metrics["exact"]["f1"] for metrics in by_dataset.values()])
    )
    macro_recall = float(
        np.mean([metrics["exact"]["recall"] for metrics in by_dataset.values()])
    )
    macro_precision = float(
        np.mean([metrics["exact"]["precision"] for metrics in by_dataset.values()])
    )
    overall["macro_exact"] = {
        "precision": macro_precision,
        "recall": macro_recall,
        "f1": macro_f1,
    }
    return {"by_dataset": by_dataset, "overall": overall}
