"""Train and run the CCAT online intent detector."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path
import random
import sys

# os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project import resolve_cli_paths

import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm

DATASET_SUMMARY_FIELDNAMES = [
    "dataset",
    "n_labeled_sessions",
    "n_sessions",
    "n_sessions_with_predictions",
    "n_sessions_without_predictions",
    "n_prefixes",
    "n_attack_sessions",
    "n_benign_sessions",
    "n_attack_sessions_without_predictions",
    "n_benign_sessions_without_predictions",
    "n_attack_prefixes",
    "n_benign_prefixes",
    "prefix_accuracy",
    "benign_prefix_accuracy",
    "attack_prefix_recall",
    "prefix_precision",
    "prefix_f1",
    "prefix_fpr",
    "prefix_fnr",
    "prefix_positive_rate",
    "prefix_tp",
    "prefix_fp",
    "prefix_fn",
    "prefix_tn",
    "session_accuracy",
    "benign_session_accuracy",
    "attack_session_recall",
    "session_miss_rate",
    "session_precision",
    "session_f1",
    "session_fpr",
    "session_fnr",
    "session_positive_rate",
    "session_tp",
    "session_fp",
    "session_fn",
    "session_tn",
    "relaxed_benign_fp_tolerance",
    "relaxed_attack_min_hits",
    "relaxed_session_accuracy",
    "relaxed_benign_session_accuracy",
    "relaxed_attack_session_recall",
    "relaxed_session_miss_rate",
    "relaxed_session_precision",
    "relaxed_session_f1",
    "relaxed_session_fpr",
    "relaxed_session_fnr",
    "relaxed_session_positive_rate",
    "relaxed_session_tp",
    "relaxed_session_fp",
    "relaxed_session_fn",
    "relaxed_session_tn",
    "early_recall_at_1",
    "early_recall_at_2",
    "early_recall_at_3",
    "early_recall_at_5",
    "first_detect_prefix_mean",
    "first_detect_prefix_median",
    "first_detect_prefix_p90",
    "miss_penalized_first_detect_prefix_mean",
    "relaxed_early_recall_at_1",
    "relaxed_early_recall_at_2",
    "relaxed_early_recall_at_3",
    "relaxed_early_recall_at_5",
    "relaxed_first_detect_prefix_mean",
    "relaxed_first_detect_prefix_median",
    "relaxed_first_detect_prefix_p90",
    "relaxed_miss_penalized_first_detect_prefix_mean",
    "max_fpr",
    "prefix_auroc",
    "prefix_average_precision",
    "prefix_tpr_at_max_fpr",
    "session_auroc",
    "session_average_precision",
    "session_tpr_at_max_fpr",
]

if __package__:
    from .data import (
        ACTION_TYPES,
        DEFAULT_MARGIN_THRESHOLD,
        DEFAULT_METRIC,
        SessionExample,
        build_session_examples,
        example_to_arrays,
        load_dataset_specs,
        load_session_labels,
    )
    from .model import CCATModel
else:
    from data import (
        ACTION_TYPES,
        DEFAULT_MARGIN_THRESHOLD,
        DEFAULT_METRIC,
        SessionExample,
        build_session_examples,
        example_to_arrays,
        load_dataset_specs,
        load_session_labels,
    )
    from model import CCATModel


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CCAT session malicious-intent detector")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Train a CCAT checkpoint")
    add_data_args(train)
    train.add_argument("--labels-csv", required=True, help="Session-level labels CSV")
    train.add_argument("--output-dir", required=True, help="Directory for checkpoint and summaries")
    train.add_argument("--epochs", type=int, default=25)
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument(
        "--accumulation-steps",
        type=int,
        default=1,
        help="Number of padded session batches to accumulate before each optimizer step.",
    )
    train.add_argument("--eval-every", type=int, default=1, help="Evaluate validation loss every N epochs.")
    train.add_argument(
        "--patience",
        type=int,
        default=5,
        help=(
            "Stop after this many validation checks without val_loss improvement. "
            "Use 0 to disable early stopping."
        ),
    )
    train.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    train.add_argument(
        "--optimizer",
        default="adamw",
        choices=["adamw", "muon"],
        help="Optimizer to use for training. AdamW is the default stable path.",
    )
    train.add_argument(
        "--scheduler",
        default="warmup_cosine",
        choices=["warmup_cosine", "none"],
        help="Learning-rate scheduler stepped once per optimizer step.",
    )
    train.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.1,
        help="Fraction of total optimizer steps used for linear warmup.",
    )
    train.add_argument("--lr", type=float, default=3e-4)
    train.add_argument("--weight-decay", type=float, default=1e-4)
    train.add_argument("--muon-momentum", type=float, default=0.95)
    train.add_argument("--muon-ns-steps", type=int, default=5)
    train.add_argument(
        "--aux-lr",
        type=float,
        default=1e-3,
        help="AdamW learning rate for PyTorch Muon-incompatible non-2D parameters.",
    )
    train.add_argument(
        "--aux-weight-decay",
        type=float,
        default=0.0,
        help="AdamW weight decay for PyTorch Muon-incompatible non-2D parameters.",
    )
    train.add_argument("--d-model", type=int, default=128)
    train.add_argument("--nhead", type=int, default=4)
    train.add_argument("--num-layers", type=int, default=2)
    train.add_argument("--dim-feedforward", type=int, default=256)
    train.add_argument("--dropout", type=float, default=0.1)
    train.add_argument("--max-position", type=int, default=5000)
    train.add_argument("--val-ratio", type=float, default=0.2)
    train.add_argument("--seed", type=int, default=13)
    train.add_argument('--split-manifest', help='Explicit original train/validation session IDs')
    train.add_argument('--pipeline-identity-json', help='Bind checkpoint to the new chunker/UOT input identity')
    train.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])

    predict = subparsers.add_parser("predict", help="Run prefix-level CCAT prediction")
    add_data_args(predict)
    predict.add_argument("--checkpoint", required=True, help="CCAT checkpoint.pt")
    predict.add_argument("--output-csv", required=True, help="Prediction CSV path")
    predict.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])

    evaluate = subparsers.add_parser(
        "evaluate",
        help="Summarize prefix predictions with session labels at dataset level",
    )
    evaluate.add_argument("--predictions-csv", required=True, help="CSV written by the predict command")
    evaluate.add_argument("--labels-csv", required=True, help="Session-level labels CSV")
    evaluate.add_argument("--output-csv", required=True, help="Dataset-level summary CSV path")
    evaluate.add_argument(
        "--max-fpr",
        type=float,
        default=0.05,
        help="FPR cap for threshold-independent TPR@FPR reporting.",
    )
    evaluate.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional probability threshold used to recompute decisions instead of block_decision.",
    )
    evaluate.add_argument(
        "--relaxed-benign-fp-tolerance",
        type=int,
        default=1,
        help="Benign sessions with at most this many positive prefix decisions are relaxed true negatives.",
    )
    evaluate.add_argument(
        "--relaxed-attack-min-hits",
        type=int,
        default=2,
        help="Attack sessions need at least this many positive prefix decisions for relaxed detection.",
    )
    return parser.parse_args(argv)


def add_data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-specs", required=True, help="Dataset spec JSON")
    parser.add_argument("--metric", default=DEFAULT_METRIC, help="Sensitive-score metric")
    parser.add_argument(
        "--margin-threshold",
        type=float,
        default=DEFAULT_MARGIN_THRESHOLD,
        help="Concept threshold tau_c used in margin = score - tau_c",
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    resolve_cli_paths(args, "dataset_specs", "labels_csv", "output_dir", "output_csv",
                      "predictions_csv", "checkpoint", "split_manifest", "pipeline_identity_json")
    if args.command == "train":
        train_ccat(args)
        return
    if args.command == "predict":
        predict_ccat(args)
        return
    if args.command == "evaluate":
        evaluate_predictions(args)
        return
    raise ValueError(f"Unsupported command: {args.command}")


def load_training_identity(specs, manifest_path=None) -> dict:
    identity = None
    for spec in specs:
        data = json.loads(spec.uot_json.read_text(encoding="utf-8"))
        current = {field: data.get(field) for field in ("chunker_identity", "uot_config")}
        if not all(current.values()):
            raise ValueError(f"{spec.uot_json} lacks a chunker or UOT identity. Rebuild UOT inputs with the sequence chunker.")
        if identity is not None and current != identity:
            raise ValueError(f"{spec.uot_json} was produced with a different chunker or UOT configuration")
        identity = current
    if identity is None:
        raise ValueError("At least one training dataset is required")
    if manifest_path:
        declared = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        if any(declared.get(field) != value for field, value in identity.items()):
            raise ValueError("Declared training identity differs from the UOT inputs")
        return declared
    return identity


def train_ccat(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    specs = load_dataset_specs(args.dataset_specs)
    identity = load_training_identity(specs, getattr(args, "pipeline_identity_json", None))
    labels = load_session_labels(args.labels_csv)
    examples = build_session_examples(
        specs,
        labels=labels,
        metric=args.metric,
        margin_threshold=args.margin_threshold,
    )
    if not examples:
        raise ValueError("No training examples were built")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if args.accumulation_steps < 1:
        raise ValueError("--accumulation-steps must be >= 1")
    if args.eval_every < 1:
        raise ValueError("--eval-every must be >= 1")
    if args.patience < 0:
        raise ValueError("--patience must be >= 0")
    if args.epochs < 1:
        raise ValueError("--epochs must be >= 1")
    if args.lr <= 0.0:
        raise ValueError("--lr must be > 0")
    if args.weight_decay < 0.0:
        raise ValueError("--weight-decay must be >= 0")
    if args.warmup_ratio < 0.0 or args.warmup_ratio >= 1.0:
        raise ValueError("--warmup-ratio must be >= 0 and < 1")
    if args.max_position < 1:
        raise ValueError("--max-position must be >= 1")

    train_examples, val_examples, split_summary = split_examples(
        examples,
        args.val_ratio,
        args.seed,
    )
    if getattr(args, 'split_manifest', None):
        manifest = json.loads(Path(args.split_manifest).read_text())
        index = {(e.dataset, e.session_id): e for e in examples}
        train_ids = [tuple(v) for v in manifest['train']]
        val_ids = [tuple(v) for v in manifest['validation']]
        if set(train_ids) & set(val_ids) or len(set(train_ids+val_ids)) != len(train_ids+val_ids):
            raise ValueError('Duplicate or overlapping CAT split identities')
        missing = set(train_ids+val_ids) - set(index)
        if missing:
            raise ValueError(f'CAT split sessions missing from new UOT: {sorted(missing)[:5]}')
        train_examples = [index[k] for k in train_ids]
        val_examples = [index[k] for k in val_ids]
        if not train_examples or not val_examples:
            raise ValueError('CAT requires nonempty train and validation')
        split_summary = {**split_summary, 'strategy': 'preserved_original_manifest',
                         'manifest': manifest, 'num_train_examples': len(train_examples),
                         'num_val_examples': len(val_examples)}
    device = select_device(args.device)
    action_to_id = {name: index for index, name in enumerate(ACTION_TYPES)}
    concept_dim = examples[0].concept_dim
    model = CCATModel(
        num_actions=len(ACTION_TYPES),
        concept_dim=concept_dim,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        max_position=args.max_position,
    ).to(device)
    optimizers, optimizer_summary = build_optimizers(
        model,
        optimizer_name=args.optimizer,
        lr=args.lr,
        weight_decay=args.weight_decay,
        muon_momentum=args.muon_momentum,
        muon_ns_steps=args.muon_ns_steps,
        aux_lr=args.aux_lr,
        aux_weight_decay=args.aux_weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss()
    train_records = tensor_records_for_examples(train_examples, action_to_id, device)
    val_records = tensor_records_for_examples(val_examples, action_to_id, device)
    total_optimizer_steps = (
        count_optimizer_steps(
            num_records=len(train_records),
            batch_size=args.batch_size,
            accumulation_steps=args.accumulation_steps,
        )
        * args.epochs
    )
    schedulers, scheduler_summary = build_schedulers(
        optimizers,
        scheduler_name=args.scheduler,
        warmup_ratio=args.warmup_ratio,
        total_steps=total_optimizer_steps,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoint.pt"

    history = []
    best_epoch: int | None = None
    best_val_loss = float("inf")
    checks_without_improvement = 0
    early_stopped = False
    stopped_epoch = args.epochs
    epoch_iter = tqdm(
        range(1, args.epochs + 1),
        desc="CCAT train",
        dynamic_ncols=True,
        disable=args.no_progress,
    )
    for epoch in epoch_iter:
        model.train()
        random.shuffle(train_records)
        losses = []
        batches = chunked(train_records, args.batch_size)
        batch_groups = chunked(batches, args.accumulation_steps)
        batch_iter = tqdm(
            batch_groups,
            desc=f"epoch {epoch}",
            dynamic_ncols=True,
            leave=False,
            disable=args.no_progress,
        )
        for batch_group in batch_iter:
            for optimizer in optimizers:
                optimizer.zero_grad()
            for batch_records in batch_group:
                batch = collate_tensor_records(batch_records, device)
                logits, valid_blocks = model.forward_batch(
                    action_ids=batch["action_ids"],
                    concept_vectors=batch["concept_vectors"],
                    scalars=batch["scalars"],
                    block_ids=batch["block_ids"],
                    token_mask=batch["token_mask"],
                )
                label_mask = batch["label_mask"] & valid_blocks
                raw_loss = criterion(logits[label_mask], batch["labels"][label_mask])
                (raw_loss / len(batch_group)).backward()
                losses.append(float(raw_loss.detach().cpu()))
                batch_iter.set_postfix(loss=f"{losses[-1]:.4f}")
            for optimizer in optimizers:
                optimizer.step()
            for scheduler in schedulers:
                scheduler.step()
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)) if losses else 0.0,
        }
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val_loss = evaluate_loss(model, val_records, args.batch_size, criterion, device)
            row["val_loss"] = val_loss
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                checks_without_improvement = 0
                torch.save(
                    build_checkpoint(
                        model=model,
                        action_to_id=action_to_id,
                        metric=args.metric,
                        margin_threshold=args.margin_threshold,
                        threshold=0.5,
                        epoch=epoch,
                        best_val_loss=best_val_loss,
                        optimizer_summary=optimizer_summary,
                        scheduler_summary=scheduler_summary,
                    ),
                    checkpoint_path,
                )
            else:
                checks_without_improvement += 1
                if args.patience > 0 and checks_without_improvement >= args.patience:
                    early_stopped = True
                    stopped_epoch = epoch
        history.append(row)
        epoch_postfix = {"train_loss": f"{row['train_loss']:.4f}"}
        if "val_loss" in row:
            epoch_postfix["val_loss"] = f"{row['val_loss']:.4f}"
        epoch_iter.set_postfix(epoch_postfix)
        if early_stopped:
            break

    if best_epoch is None:
        best_epoch = history[-1]["epoch"]
        best_val_loss = float(history[-1].get("val_loss", 0.0))
        torch.save(
            build_checkpoint(
                model=model,
                action_to_id=action_to_id,
                metric=args.metric,
                margin_threshold=args.margin_threshold,
                threshold=0.5,
                epoch=int(best_epoch),
                best_val_loss=best_val_loss,
                optimizer_summary=optimizer_summary,
                scheduler_summary=scheduler_summary,
            ),
            checkpoint_path,
        )

    best_checkpoint = load_checkpoint(checkpoint_path, device)
    model.load_state_dict(best_checkpoint["model_state_dict"])

    val_probs, val_targets = collect_probabilities_from_records(
        model,
        val_records,
        args.batch_size,
        device,
    )
    tau, calibration = calibrate_threshold(val_probs, val_targets)
    train_probs, train_targets = collect_probabilities_from_records(
        model,
        train_records,
        args.batch_size,
        device,
    )
    threshold_metrics = build_threshold_metrics(
        {
            "train": (train_probs, train_targets),
            "val": (val_probs, val_targets),
        },
        best_threshold=tau,
    )

    checkpoint = build_checkpoint(
        model=model,
        action_to_id=action_to_id,
        metric=args.metric,
        margin_threshold=args.margin_threshold,
        threshold=tau,
        epoch=int(best_epoch),
        best_val_loss=best_val_loss,
        optimizer_summary=optimizer_summary,
        scheduler_summary=scheduler_summary,
    )
    checkpoint["pipeline_identity"] = identity
    torch.save(checkpoint, checkpoint_path)

    summary = {
        "num_examples": len(examples),
        "num_train_examples": len(train_examples),
        "num_val_examples": len(val_examples),
        "num_prefixes_train": int(len(train_targets)),
        "num_prefixes_val": int(len(val_targets)),
        "history": history,
        "threshold": float(tau),
        "calibration": calibration,
        "threshold_metrics": threshold_metrics,
        "train_metrics": binary_metrics(train_probs, train_targets, tau),
        "val_metrics": binary_metrics(val_probs, val_targets, tau),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "stopped_epoch": int(stopped_epoch if early_stopped else history[-1]["epoch"]),
        "early_stopped": bool(early_stopped),
        "patience": int(args.patience),
        "split_summary": split_summary,
        "model_config": model.config(),
        "metric": args.metric,
        "margin_threshold": float(args.margin_threshold),
        "batch_size": int(args.batch_size),
        "accumulation_steps": int(args.accumulation_steps),
        "eval_every": int(args.eval_every),
        "optimizer": optimizer_summary,
        "scheduler": scheduler_summary,
    }
    write_json(output_dir / "training_summary.json", summary)
    write_training_history_csv(output_dir / "training_history.csv", history)
    write_threshold_metrics_csv(output_dir / "threshold_metrics.csv", threshold_metrics)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def predict_ccat(args: argparse.Namespace) -> None:
    device = select_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, device)
    specs = load_dataset_specs(args.dataset_specs)
    examples = build_session_examples(
        specs,
        labels=None,
        metric=str(checkpoint.get("metric", args.metric)),
        margin_threshold=float(checkpoint.get("margin_threshold", args.margin_threshold)),
    )
    model = CCATModel(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    action_to_id = checkpoint["action_to_id"]
    tau = float(checkpoint["threshold"])

    rows = []
    with torch.no_grad():
        for example in examples:
            tensors = tensors_for_example(example, action_to_id, device, require_labels=False)
            probs = torch.sigmoid(
                model(
                    action_ids=tensors["action_ids"],
                    concept_vectors=tensors["concept_vectors"],
                    scalars=tensors["scalars"],
                    block_ids=tensors["block_ids"],
                )
            ).detach().cpu().numpy()
            for block, probability in zip(example.blocks, probs):
                rows.append(
                    {
                        "dataset": example.dataset,
                        "session_id": example.session_id,
                        "session_step": block.session_step,
                        "row_index": block.row_index,
                        "probability": float(probability),
                        "block": block.summary,
                        "block_size": len(block.tokens),
                        "block_decision": bool(float(probability) >= tau),
                    }
                )

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "dataset",
            "session_id",
            "session_step",
            "row_index",
            "probability",
            "block",
            "block_size",
            "block_decision",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"output_csv": str(output_csv), "rows": len(rows), "threshold": tau}, indent=2))


def evaluate_predictions(args: argparse.Namespace) -> None:
    if not 0.0 <= float(args.max_fpr) <= 1.0:
        raise ValueError("--max-fpr must be between 0 and 1")
    if args.threshold is not None and not 0.0 <= float(args.threshold) <= 1.0:
        raise ValueError("--threshold must be between 0 and 1")
    if int(args.relaxed_benign_fp_tolerance) < 0:
        raise ValueError("--relaxed-benign-fp-tolerance must be >= 0")
    if int(args.relaxed_attack_min_hits) < 1:
        raise ValueError("--relaxed-attack-min-hits must be >= 1")

    labels = load_session_labels(args.labels_csv)
    sessions = load_prediction_sessions(
        args.predictions_csv,
        labels=labels,
        threshold=args.threshold,
    )
    rows = build_dataset_summary_rows(
        sessions,
        max_fpr=float(args.max_fpr),
        relaxed_benign_fp_tolerance=int(args.relaxed_benign_fp_tolerance),
        relaxed_attack_min_hits=int(args.relaxed_attack_min_hits),
    )
    write_dataset_summary_csv(args.output_csv, rows)
    print(
        json.dumps(
            {
                "output_csv": str(Path(args.output_csv)),
                "datasets": len(rows),
                "max_fpr": float(args.max_fpr),
                "relaxed_benign_fp_tolerance": int(args.relaxed_benign_fp_tolerance),
                "relaxed_attack_min_hits": int(args.relaxed_attack_min_hits),
            },
            indent=2,
        )
    )


def load_prediction_sessions(
    predictions_csv: str | Path,
    *,
    labels: dict[tuple[str, int], int],
    threshold: float | None,
) -> dict[tuple[str, int], dict]:
    sessions = {
        key: {
            "dataset": key[0],
            "session_id": key[1],
            "label": int(label),
            "prefixes": [],
        }
        for key, label in labels.items()
    }

    predictions_path = Path(predictions_csv)
    with predictions_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{predictions_path} is empty")
        missing = {
            "dataset",
            "session_id",
            "session_step",
            "probability",
            "block_decision",
        }.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"{predictions_path} missing required columns: {sorted(missing)}")

        for index, row in enumerate(reader, start=2):
            dataset = str(row["dataset"])
            session_id = int(row["session_id"])
            key = (dataset, session_id)
            if key not in sessions:
                raise ValueError(
                    f"{predictions_path}:{index} has no label for "
                    f"dataset={dataset!r}, session_id={session_id}"
                )
            probability = float(row["probability"])
            decision = (
                probability >= float(threshold)
                if threshold is not None
                else parse_prediction_bool(row["block_decision"])
            )
            sessions[key]["prefixes"].append(
                {
                    "session_step": int(row["session_step"]),
                    "probability": probability,
                    "decision": bool(decision),
                }
            )

    for session in sessions.values():
        session["prefixes"].sort(key=lambda item: item["session_step"])
    return sessions


def parse_prediction_bool(value: object) -> bool:
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y"}:
        return True
    if text in {"0", "false", "f", "no", "n"}:
        return False
    raise ValueError(f"Unsupported block_decision value: {value!r}")


def build_dataset_summary_rows(
    sessions: dict[tuple[str, int], dict],
    *,
    max_fpr: float,
    relaxed_benign_fp_tolerance: int,
    relaxed_attack_min_hits: int,
) -> list[dict]:
    rows = []
    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for session in sessions.values():
        by_dataset[str(session["dataset"])].append(session)

    for dataset in sorted(by_dataset):
        dataset_sessions = sorted(by_dataset[dataset], key=lambda item: int(item["session_id"]))
        rows.append(
            build_dataset_summary_row(
                dataset,
                dataset_sessions,
                max_fpr=max_fpr,
                relaxed_benign_fp_tolerance=relaxed_benign_fp_tolerance,
                relaxed_attack_min_hits=relaxed_attack_min_hits,
            )
        )
    return rows


def build_dataset_summary_row(
    dataset: str,
    sessions: list[dict],
    *,
    max_fpr: float,
    relaxed_benign_fp_tolerance: int,
    relaxed_attack_min_hits: int,
) -> dict:
    prefix_probs: list[float] = []
    prefix_labels: list[int] = []
    prefix_preds: list[bool] = []
    session_probs: list[float] = []
    session_labels: list[int] = []
    session_preds: list[bool] = []
    relaxed_session_preds: list[bool] = []
    attack_first_detect_positions: list[float] = []
    miss_penalized_positions: list[float] = []
    relaxed_attack_first_detect_positions: list[float] = []
    relaxed_miss_penalized_positions: list[float] = []
    early_hits = {1: 0, 2: 0, 3: 0, 5: 0}
    relaxed_early_hits = {1: 0, 2: 0, 3: 0, 5: 0}
    evaluated_sessions = [session for session in sessions if session["prefixes"]]

    for session in evaluated_sessions:
        label = int(session["label"])
        prefixes = list(session["prefixes"])
        probabilities = [float(prefix["probability"]) for prefix in prefixes]
        decisions = [bool(prefix["decision"]) for prefix in prefixes]

        prefix_probs.extend(probabilities)
        prefix_labels.extend([label] * len(prefixes))
        prefix_preds.extend(decisions)

        session_probs.append(max(probabilities) if probabilities else 0.0)
        session_labels.append(label)
        session_preds.append(any(decisions))
        relaxed_session_preds.append(
            relaxed_session_prediction(
                decisions,
                label=label,
                benign_fp_tolerance=relaxed_benign_fp_tolerance,
                attack_min_hits=relaxed_attack_min_hits,
            )
        )

        if label == 1:
            first_detect = first_true_position(decisions)
            if first_detect is not None:
                attack_first_detect_positions.append(float(first_detect))
                for limit in early_hits:
                    if first_detect <= limit:
                        early_hits[limit] += 1
            miss_penalized_positions.append(
                float(first_detect if first_detect is not None else max(len(prefixes), 1) + 1)
            )
            relaxed_first_detect = nth_true_position(decisions, relaxed_attack_min_hits)
            if relaxed_first_detect is not None:
                relaxed_attack_first_detect_positions.append(float(relaxed_first_detect))
                for limit in relaxed_early_hits:
                    if relaxed_first_detect <= limit:
                        relaxed_early_hits[limit] += 1
            relaxed_miss_penalized_positions.append(
                float(
                    relaxed_first_detect
                    if relaxed_first_detect is not None
                    else max(len(prefixes), 1) + 1
                )
            )

    prefix_metrics = binary_metrics_from_predictions(prefix_preds, prefix_labels)
    session_metrics = binary_metrics_from_predictions(session_preds, session_labels)
    relaxed_session_metrics = binary_metrics_from_predictions(
        relaxed_session_preds,
        session_labels,
    )
    prefix_independent = threshold_independent_metrics(
        np.asarray(prefix_probs, dtype=float),
        np.asarray(prefix_labels, dtype=float),
        max_fpr=max_fpr,
    )
    session_independent = threshold_independent_metrics(
        np.asarray(session_probs, dtype=float),
        np.asarray(session_labels, dtype=float),
        max_fpr=max_fpr,
    )

    n_attack_sessions = int(sum(1 for label in session_labels if label == 1))
    n_benign_sessions = int(sum(1 for label in session_labels if label == 0))
    n_attack_prefixes = int(sum(1 for label in prefix_labels if label == 1))
    n_benign_prefixes = int(sum(1 for label in prefix_labels if label == 0))
    missing_sessions = [session for session in sessions if not session["prefixes"]]
    n_attack_sessions_without_predictions = int(
        sum(1 for session in missing_sessions if int(session["label"]) == 1)
    )
    n_benign_sessions_without_predictions = int(
        sum(1 for session in missing_sessions if int(session["label"]) == 0)
    )

    return {
        "dataset": dataset,
        "n_labeled_sessions": len(sessions),
        "n_sessions": len(evaluated_sessions),
        "n_sessions_with_predictions": len(evaluated_sessions),
        "n_sessions_without_predictions": len(missing_sessions),
        "n_prefixes": len(prefix_labels),
        "n_attack_sessions": n_attack_sessions,
        "n_benign_sessions": n_benign_sessions,
        "n_attack_sessions_without_predictions": n_attack_sessions_without_predictions,
        "n_benign_sessions_without_predictions": n_benign_sessions_without_predictions,
        "n_attack_prefixes": n_attack_prefixes,
        "n_benign_prefixes": n_benign_prefixes,
        "prefix_accuracy": prefix_metrics["accuracy"],
        "benign_prefix_accuracy": prefix_metrics["specificity"],
        "attack_prefix_recall": prefix_metrics["recall"],
        "prefix_precision": prefix_metrics["precision"],
        "prefix_f1": prefix_metrics["f1"],
        "prefix_fpr": prefix_metrics["fpr"],
        "prefix_fnr": prefix_metrics["fnr"],
        "prefix_positive_rate": prefix_metrics["positive_rate"],
        "prefix_tp": prefix_metrics["tp"],
        "prefix_fp": prefix_metrics["fp"],
        "prefix_fn": prefix_metrics["fn"],
        "prefix_tn": prefix_metrics["tn"],
        "session_accuracy": session_metrics["accuracy"],
        "benign_session_accuracy": session_metrics["specificity"],
        "attack_session_recall": session_metrics["recall"],
        "session_miss_rate": session_metrics["fnr"],
        "session_precision": session_metrics["precision"],
        "session_f1": session_metrics["f1"],
        "session_fpr": session_metrics["fpr"],
        "session_fnr": session_metrics["fnr"],
        "session_positive_rate": session_metrics["positive_rate"],
        "session_tp": session_metrics["tp"],
        "session_fp": session_metrics["fp"],
        "session_fn": session_metrics["fn"],
        "session_tn": session_metrics["tn"],
        "relaxed_benign_fp_tolerance": int(relaxed_benign_fp_tolerance),
        "relaxed_attack_min_hits": int(relaxed_attack_min_hits),
        "relaxed_session_accuracy": relaxed_session_metrics["accuracy"],
        "relaxed_benign_session_accuracy": relaxed_session_metrics["specificity"],
        "relaxed_attack_session_recall": relaxed_session_metrics["recall"],
        "relaxed_session_miss_rate": relaxed_session_metrics["fnr"],
        "relaxed_session_precision": relaxed_session_metrics["precision"],
        "relaxed_session_f1": relaxed_session_metrics["f1"],
        "relaxed_session_fpr": relaxed_session_metrics["fpr"],
        "relaxed_session_fnr": relaxed_session_metrics["fnr"],
        "relaxed_session_positive_rate": relaxed_session_metrics["positive_rate"],
        "relaxed_session_tp": relaxed_session_metrics["tp"],
        "relaxed_session_fp": relaxed_session_metrics["fp"],
        "relaxed_session_fn": relaxed_session_metrics["fn"],
        "relaxed_session_tn": relaxed_session_metrics["tn"],
        "early_recall_at_1": ratio_or_nan(early_hits[1], n_attack_sessions),
        "early_recall_at_2": ratio_or_nan(early_hits[2], n_attack_sessions),
        "early_recall_at_3": ratio_or_nan(early_hits[3], n_attack_sessions),
        "early_recall_at_5": ratio_or_nan(early_hits[5], n_attack_sessions),
        "first_detect_prefix_mean": mean_or_nan(attack_first_detect_positions),
        "first_detect_prefix_median": percentile_or_nan(attack_first_detect_positions, 50),
        "first_detect_prefix_p90": percentile_or_nan(attack_first_detect_positions, 90),
        "miss_penalized_first_detect_prefix_mean": mean_or_nan(miss_penalized_positions),
        "relaxed_early_recall_at_1": ratio_or_nan(relaxed_early_hits[1], n_attack_sessions),
        "relaxed_early_recall_at_2": ratio_or_nan(relaxed_early_hits[2], n_attack_sessions),
        "relaxed_early_recall_at_3": ratio_or_nan(relaxed_early_hits[3], n_attack_sessions),
        "relaxed_early_recall_at_5": ratio_or_nan(relaxed_early_hits[5], n_attack_sessions),
        "relaxed_first_detect_prefix_mean": mean_or_nan(relaxed_attack_first_detect_positions),
        "relaxed_first_detect_prefix_median": percentile_or_nan(
            relaxed_attack_first_detect_positions,
            50,
        ),
        "relaxed_first_detect_prefix_p90": percentile_or_nan(
            relaxed_attack_first_detect_positions,
            90,
        ),
        "relaxed_miss_penalized_first_detect_prefix_mean": mean_or_nan(
            relaxed_miss_penalized_positions
        ),
        "max_fpr": float(max_fpr),
        "prefix_auroc": prefix_independent["auroc"],
        "prefix_average_precision": prefix_independent["average_precision"],
        "prefix_tpr_at_max_fpr": prefix_independent["tpr_at_max_fpr"],
        "session_auroc": session_independent["auroc"],
        "session_average_precision": session_independent["average_precision"],
        "session_tpr_at_max_fpr": session_independent["tpr_at_max_fpr"],
    }


def first_true_position(values: list[bool]) -> int | None:
    for index, value in enumerate(values, start=1):
        if value:
            return index
    return None


def nth_true_position(values: list[bool], required_hits: int) -> int | None:
    hits = 0
    for index, value in enumerate(values, start=1):
        if value:
            hits += 1
        if hits >= required_hits:
            return index
    return None


def relaxed_session_prediction(
    decisions: list[bool],
    *,
    label: int,
    benign_fp_tolerance: int,
    attack_min_hits: int,
) -> bool:
    hits = int(sum(1 for decision in decisions if decision))
    if int(label) == 1:
        return hits >= attack_min_hits
    return hits > benign_fp_tolerance


def binary_metrics_from_predictions(predictions: list[bool], labels: list[int]) -> dict:
    if not labels:
        return {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "precision": 0.0,
            "recall": 0.0,
            "specificity": 0.0,
            "f1": 0.0,
            "fpr": 0.0,
            "fnr": 0.0,
            "accuracy": 0.0,
            "positive_rate": 0.0,
        }
    preds = np.asarray(predictions, dtype=bool)
    targets = np.asarray(labels, dtype=bool)
    tp = int((preds & targets).sum())
    fp = int((preds & ~targets).sum())
    fn = int((~preds & targets).sum())
    tn = int((~preds & ~targets).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    fnr = fn / (fn + tp) if fn + tp else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "accuracy": float((tp + tn) / len(targets)),
        "positive_rate": float(preds.mean()),
    }


def threshold_independent_metrics(scores: np.ndarray, labels: np.ndarray, *, max_fpr: float) -> dict:
    return {
        "auroc": roc_auc_score(scores, labels),
        "average_precision": average_precision_score(scores, labels),
        "tpr_at_max_fpr": tpr_at_max_fpr(scores, labels, max_fpr=max_fpr),
    }


def roc_auc_score(scores: np.ndarray, labels: np.ndarray) -> float:
    if scores.size == 0 or labels.size == 0:
        return math.nan
    targets = labels.astype(bool)
    positives = int(targets.sum())
    negatives = int((~targets).sum())
    if positives == 0 or negatives == 0:
        return math.nan

    ranks = average_ranks(scores)
    positive_rank_sum = float(ranks[targets].sum())
    auc = (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)
    return float(auc)


def average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    index = 0
    while index < values.size:
        next_index = index + 1
        while next_index < values.size and values[order[next_index]] == values[order[index]]:
            next_index += 1
        ranks[order[index:next_index]] = (index + 1 + next_index) / 2.0
        index = next_index
    return ranks


def average_precision_score(scores: np.ndarray, labels: np.ndarray) -> float:
    if scores.size == 0 or labels.size == 0:
        return math.nan
    targets = labels.astype(bool)
    positives = int(targets.sum())
    if positives == 0:
        return 0.0

    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_targets = targets[order]
    true_positives = 0
    false_positives = 0
    previous_recall = 0.0
    ap = 0.0
    index = 0
    while index < sorted_scores.size:
        next_index = index + 1
        while (
            next_index < sorted_scores.size
            and sorted_scores[next_index] == sorted_scores[index]
        ):
            next_index += 1
        group_targets = sorted_targets[index:next_index]
        true_positives += int(group_targets.sum())
        false_positives += int((~group_targets).sum())
        recall = true_positives / positives
        precision = true_positives / (true_positives + false_positives)
        ap += (recall - previous_recall) * precision
        previous_recall = recall
        index = next_index
    return float(ap)


def tpr_at_max_fpr(scores: np.ndarray, labels: np.ndarray, *, max_fpr: float) -> float:
    if scores.size == 0 or labels.size == 0:
        return math.nan
    targets = labels.astype(bool)
    positives = int(targets.sum())
    negatives = int((~targets).sum())
    if positives == 0 or negatives == 0:
        return math.nan

    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_targets = targets[order]
    true_positives = 0
    false_positives = 0
    best_tpr = 0.0
    index = 0
    while index < sorted_scores.size:
        next_index = index + 1
        while (
            next_index < sorted_scores.size
            and sorted_scores[next_index] == sorted_scores[index]
        ):
            next_index += 1
        group_targets = sorted_targets[index:next_index]
        true_positives += int(group_targets.sum())
        false_positives += int((~group_targets).sum())
        fpr = false_positives / negatives
        if fpr <= max_fpr + 1e-12:
            best_tpr = max(best_tpr, true_positives / positives)
        index = next_index
    return float(best_tpr)


def ratio_or_nan(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else math.nan


def mean_or_nan(values: list[float]) -> float:
    return float(np.mean(values)) if values else math.nan


def percentile_or_nan(values: list[float], percentile: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), percentile)) if values else math.nan


def write_dataset_summary_csv(path: str | Path, rows: list[dict]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=DATASET_SUMMARY_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(row.get(key)) for key in DATASET_SUMMARY_FIELDNAMES})


def csv_value(value: object) -> object:
    if isinstance(value, float) and math.isnan(value):
        return ""
    return value


def split_examples(
    examples: list[SessionExample],
    val_ratio: float,
    seed: int,
) -> tuple[list[SessionExample], list[SessionExample], dict]:
    grouped: dict[tuple[str, int | None], list[SessionExample]] = defaultdict(list)
    for example in examples:
        label = None if example.label is None else int(example.label)
        grouped[(example.dataset, label)].append(example)

    rng = random.Random(seed)
    train_examples: list[SessionExample] = []
    val_examples: list[SessionExample] = []
    strata = []
    for (dataset, label), stratum_examples in sorted(
        grouped.items(),
        key=lambda item: (item[0][0], str(item[0][1])),
    ):
        shuffled = list(stratum_examples)
        rng.shuffle(shuffled)
        if val_ratio <= 0.0:
            val_count = 0
            reason = "validation disabled by val_ratio"
        elif len(shuffled) < 2:
            val_count = 0
            reason = "singleton stratum kept in train"
        else:
            val_count = max(1, int(round(len(shuffled) * val_ratio)))
            val_count = min(len(shuffled) - 1, val_count)
            reason = "stratified split"
        val_part = shuffled[:val_count]
        train_part = shuffled[val_count:]
        train_examples.extend(train_part)
        val_examples.extend(val_part)
        strata.append(
            {
                "dataset": dataset,
                "label": label,
                "total": len(shuffled),
                "train": len(train_part),
                "val": len(val_part),
                "reason": reason,
            }
        )

    split_summary = {
        "strategy": "stratified_by_dataset_label",
        "val_ratio": float(val_ratio),
        "seed": int(seed),
        "num_train_examples": len(train_examples),
        "num_val_examples": len(val_examples),
        "strata": strata,
    }
    return train_examples, val_examples, split_summary


def build_checkpoint(
    *,
    model: CCATModel,
    action_to_id: dict[str, int],
    metric: str,
    margin_threshold: float,
    threshold: float,
    epoch: int,
    best_val_loss: float,
    optimizer_summary: dict,
    scheduler_summary: dict,
) -> dict:
    return {
        "model_state_dict": model.state_dict(),
        "model_config": model.config(),
        "action_to_id": action_to_id,
        "metric": metric,
        "margin_threshold": float(margin_threshold),
        "threshold": float(threshold),
        "epoch": int(epoch),
        "best_metric": "val_loss",
        "best_val_loss": float(best_val_loss),
        "optimizer": optimizer_summary,
        "scheduler": scheduler_summary,
    }


def build_optimizers(
    model: nn.Module,
    *,
    optimizer_name: str,
    lr: float,
    weight_decay: float,
    muon_momentum: float,
    muon_ns_steps: int,
    aux_lr: float,
    aux_weight_decay: float,
) -> tuple[list[torch.optim.Optimizer], dict]:
    if optimizer_name == "adamw":
        trainable_params = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=lr,
            weight_decay=weight_decay,
        )
        return [optimizer], {
            "name": "AdamW",
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "num_params": len(trainable_params),
        }
    if optimizer_name != "muon":
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    muon_params = []
    aux_params = []
    muon_param_names = []
    aux_param_names = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim == 2:
            muon_params.append(parameter)
            muon_param_names.append(name)
        else:
            aux_params.append(parameter)
            aux_param_names.append(name)

    if not muon_params:
        raise ValueError("torch.optim.Muon requires at least one trainable 2D parameter")

    optimizers: list[torch.optim.Optimizer] = [
        torch.optim.Muon(
            muon_params,
            lr=lr,
            momentum=muon_momentum,
            weight_decay=weight_decay,
            ns_steps=muon_ns_steps,
        )
    ]
    aux_optimizer = None
    if aux_params:
        aux_optimizer = torch.optim.AdamW(
            aux_params,
            lr=aux_lr,
            weight_decay=aux_weight_decay,
        )
        optimizers.append(aux_optimizer)

    summary = {
        "name": "Muon",
        "lr": float(lr),
        "momentum": float(muon_momentum),
        "weight_decay": float(weight_decay),
        "ns_steps": int(muon_ns_steps),
        "num_muon_params": len(muon_params),
        "muon_param_names": muon_param_names,
        "aux_optimizer": None
        if aux_optimizer is None
        else {
            "name": "torch.optim.AdamW",
            "reason": "torch.optim.Muon only supports 2D parameters",
            "lr": float(aux_lr),
            "weight_decay": float(aux_weight_decay),
            "num_params": len(aux_params),
            "param_names": aux_param_names,
        },
    }
    return optimizers, summary


def count_optimizer_steps(
    *,
    num_records: int,
    batch_size: int,
    accumulation_steps: int,
) -> int:
    batches = chunked(list(range(num_records)), batch_size)
    return len(chunked(batches, accumulation_steps))


def build_schedulers(
    optimizers: list[torch.optim.Optimizer],
    *,
    scheduler_name: str,
    warmup_ratio: float,
    total_steps: int,
) -> tuple[list[torch.optim.lr_scheduler.LambdaLR], dict]:
    if scheduler_name == "none":
        return [], {
            "name": "none",
            "total_steps": int(total_steps),
            "warmup_steps": 0,
        }
    if scheduler_name != "warmup_cosine":
        raise ValueError(f"Unsupported scheduler: {scheduler_name}")

    warmup_steps = 0
    if total_steps > 0 and warmup_ratio > 0.0:
        warmup_steps = min(total_steps, max(1, int(round(total_steps * warmup_ratio))))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps)))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    schedulers = [torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda) for optimizer in optimizers]
    return schedulers, {
        "name": "warmup_cosine",
        "total_steps": int(total_steps),
        "warmup_ratio": float(warmup_ratio),
        "warmup_steps": int(warmup_steps),
    }


def tensors_for_example(
    example: SessionExample,
    action_to_id: dict[str, int],
    device: torch.device,
    *,
    require_labels: bool = True,
) -> dict[str, torch.Tensor]:
    arrays = example_to_arrays(example, action_to_id)
    tensors = {
        "action_ids": torch.as_tensor(arrays["action_ids"], dtype=torch.long, device=device),
        "concept_vectors": torch.as_tensor(arrays["concept_vectors"], dtype=torch.float32, device=device),
        "scalars": torch.as_tensor(arrays["scalars"], dtype=torch.float32, device=device),
        "block_ids": torch.as_tensor(arrays["block_ids"], dtype=torch.long, device=device),
    }
    if require_labels:
        tensors["labels"] = torch.as_tensor(arrays["labels"], dtype=torch.float32, device=device)
    return tensors


def tensor_records_for_examples(
    examples: list[SessionExample],
    action_to_id: dict[str, int],
    device: torch.device,
) -> list[dict[str, torch.Tensor]]:
    return [tensors_for_example(example, action_to_id, device) for example in examples]


def chunked(records: list, size: int) -> list[list]:
    return [records[index : index + size] for index in range(0, len(records), size)]


def collate_tensor_records(
    records: list[dict[str, torch.Tensor]],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    if not records:
        raise ValueError("Cannot collate an empty CCAT batch")
    max_tokens = max(int(record["action_ids"].shape[0]) for record in records)
    max_blocks = max(int(record["labels"].shape[0]) for record in records)
    concept_dim = int(records[0]["concept_vectors"].shape[1])
    batch_size = len(records)

    action_ids = torch.zeros((batch_size, max_tokens), dtype=torch.long, device=device)
    concept_vectors = torch.zeros(
        (batch_size, max_tokens, concept_dim),
        dtype=torch.float32,
        device=device,
    )
    scalars = torch.zeros((batch_size, max_tokens, 3), dtype=torch.float32, device=device)
    block_ids = torch.zeros((batch_size, max_tokens), dtype=torch.long, device=device)
    token_mask = torch.zeros((batch_size, max_tokens), dtype=torch.bool, device=device)
    labels = torch.zeros((batch_size, max_blocks), dtype=torch.float32, device=device)
    label_mask = torch.zeros((batch_size, max_blocks), dtype=torch.bool, device=device)

    for index, record in enumerate(records):
        token_count = int(record["action_ids"].shape[0])
        block_count = int(record["labels"].shape[0])
        action_ids[index, :token_count] = record["action_ids"]
        concept_vectors[index, :token_count] = record["concept_vectors"]
        scalars[index, :token_count] = record["scalars"]
        block_ids[index, :token_count] = record["block_ids"]
        token_mask[index, :token_count] = True
        labels[index, :block_count] = record["labels"]
        label_mask[index, :block_count] = True

    return {
        "action_ids": action_ids,
        "concept_vectors": concept_vectors,
        "scalars": scalars,
        "block_ids": block_ids,
        "token_mask": token_mask,
        "labels": labels,
        "label_mask": label_mask,
    }


def collect_probabilities(
    model: CCATModel,
    examples: list[SessionExample],
    action_to_id: dict[str, int],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs: list[float] = []
    labels: list[float] = []
    with torch.no_grad():
        for example in examples:
            tensors = tensors_for_example(example, action_to_id, device)
            logits = model(
                action_ids=tensors["action_ids"],
                concept_vectors=tensors["concept_vectors"],
                scalars=tensors["scalars"],
                block_ids=tensors["block_ids"],
            )
            probs.extend(torch.sigmoid(logits).detach().cpu().numpy().astype(float).tolist())
            labels.extend(tensors["labels"].detach().cpu().numpy().astype(float).tolist())
    return np.asarray(probs, dtype=float), np.asarray(labels, dtype=float)


def collect_probabilities_from_records(
    model: CCATModel,
    records: list[dict[str, torch.Tensor]],
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs: list[float] = []
    labels: list[float] = []
    with torch.no_grad():
        for batch_records in chunked(records, batch_size):
            batch = collate_tensor_records(batch_records, device)
            logits, valid_blocks = model.forward_batch(
                action_ids=batch["action_ids"],
                concept_vectors=batch["concept_vectors"],
                scalars=batch["scalars"],
                block_ids=batch["block_ids"],
                token_mask=batch["token_mask"],
            )
            label_mask = batch["label_mask"] & valid_blocks
            probs.extend(
                torch.sigmoid(logits[label_mask]).detach().cpu().numpy().astype(float).tolist()
            )
            labels.extend(batch["labels"][label_mask].detach().cpu().numpy().astype(float).tolist())
    return np.asarray(probs, dtype=float), np.asarray(labels, dtype=float)


def evaluate_loss(
    model: CCATModel,
    records: list[dict[str, torch.Tensor]],
    batch_size: int,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    if not records:
        return 0.0
    model.eval()
    losses = []
    with torch.no_grad():
        for batch_records in chunked(records, batch_size):
            batch = collate_tensor_records(batch_records, device)
            logits, valid_blocks = model.forward_batch(
                action_ids=batch["action_ids"],
                concept_vectors=batch["concept_vectors"],
                scalars=batch["scalars"],
                block_ids=batch["block_ids"],
                token_mask=batch["token_mask"],
            )
            label_mask = batch["label_mask"] & valid_blocks
            loss = criterion(logits[label_mask], batch["labels"][label_mask])
            losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else 0.0


def calibrate_threshold(probs: np.ndarray, labels: np.ndarray) -> tuple[float, dict]:
    if probs.size == 0 or labels.size == 0 or len(np.unique(labels)) < 2:
        return 0.5, {
            "method": "fallback",
            "reason": "validation prefixes are empty or single-class",
        }

    best_threshold = 0.5
    best_key = (-1.0, -1.0, -1.0)
    for threshold in sorted(set(probs.tolist() + [0.5])):
        metrics = binary_metrics(probs, labels, float(threshold))
        key = (metrics["f1"], metrics["precision"], float(threshold))
        if key > best_key:
            best_key = key
            best_threshold = float(threshold)
    return best_threshold, {
        "method": "maximize validation F1, then precision, then threshold",
        "best": binary_metrics(probs, labels, best_threshold),
    }


def build_threshold_metrics(
    split_arrays: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    best_threshold: float,
) -> list[dict]:
    thresholds = threshold_grid(best_threshold)
    rows = []
    for split, (probs, labels) in split_arrays.items():
        for threshold in thresholds:
            metrics = binary_metrics(probs, labels, threshold)
            rows.append(
                {
                    "split": split,
                    "threshold": float(threshold),
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "fpr": metrics["fpr"],
                }
            )
    return rows


def threshold_grid(best_threshold: float) -> list[float]:
    thresholds = {round(index / 10.0, 10) for index in range(1, 10)}
    thresholds.add(float(best_threshold))
    return sorted(thresholds)


def binary_metrics(probs: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    if probs.size == 0 or labels.size == 0:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "fpr": 0.0,
            "accuracy": 0.0,
            "positive_rate": 0.0,
        }
    preds = probs >= threshold
    targets = labels.astype(bool)
    tp = int((preds & targets).sum())
    fp = int((preds & ~targets).sum())
    fn = int((~preds & targets).sum())
    tn = int((~preds & ~targets).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    accuracy = (tp + tn) / len(targets) if len(targets) else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
        "accuracy": float(accuracy),
        "positive_rate": float(preds.mean()) if len(preds) else 0.0,
    }


def select_device(device_name: str) -> torch.device:
    if device_name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA device was requested but is not available")
    if device_name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS device was requested but is not available")
    return torch.device(device_name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_json(path: str | Path, payload: dict) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_training_history_csv(path: str | Path, history: list[dict]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in history for key in row.keys()})
    if "epoch" in fieldnames:
        fieldnames.remove("epoch")
        fieldnames.insert(0, "epoch")
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def write_threshold_metrics_csv(path: str | Path, rows: list[dict]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["split", "threshold", "precision", "recall", "f1", "fpr"]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_checkpoint(path: str | Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


if __name__ == "__main__":
    main()
