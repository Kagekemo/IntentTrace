"""CSV inference and strict Teacher agreement evaluation."""

import csv
import json
from pathlib import Path
import time

from .boundaries import PREPROCESS_VERSION, align_teacher, lexical_units, split_prompt
from .data import read_teachers, write_json
from .progress import progress
from .types import chunked_prompt_to_dict


def read_prompt_csv(filename, column="prompt"):
    path = Path(filename).expanduser().resolve()
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if column not in (reader.fieldnames or []):
            raise ValueError(f"{path}: missing column {column!r}")
        for index, row in enumerate(reader):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}: malformed CSV row {index}")
            rows.append({"row_index": index, "prompt": row[column]})
    return path, rows


def synchronize(device):
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _prompts_match(predicted, teacher):
    """Ignore surrounding whitespace only; retain each source's character offsets."""
    return predicted == teacher or (
        isinstance(predicted, str) and isinstance(teacher, str)
        and predicted.strip() == teacher.strip()
    )


def evaluation_data(prediction_paths, teacher_paths, pair_csvs=None):
    if len(prediction_paths) != len(teacher_paths):
        raise ValueError("Pair each --prediction-json with one --teacher-json in the same order")
    if pair_csvs is not None and len(pair_csvs) != len(teacher_paths):
        raise ValueError('Pair each --pair-csv with a Teacher JSON')
    records, scores, audits, prediction_thresholds = [], [], [], []
    seen_names = set()
    with progress(total=len(teacher_paths), desc="Evaluate JSON pairs", unit="file") as file_bar:
        for pair_index, (prediction_path, teacher_path) in enumerate(zip(prediction_paths, teacher_paths)):
            dataset = Path(teacher_path).stem
            if dataset in seen_names:
                raise ValueError("Teacher basenames must be unique for per-dataset reporting")
            seen_names.add(dataset)
            prediction = json.loads(Path(prediction_path).read_text(encoding="utf-8"))
            prediction_thresholds.append({"dataset": dataset, "threshold": prediction.get("metadata", {}).get("threshold")})
            teacher = json.loads(Path(teacher_path).read_text(encoding="utf-8"))
            if prediction.get("version") != 1:
                raise ValueError("Unsupported prediction JSON version")
            pair = Path(pair_csvs[pair_index]) if pair_csvs else None
            valid, audit = read_teachers([{"dataset": dataset, "teacher": Path(teacher_path), "pair_csv": pair}], progress_position=1)
            audits.append(audit)
            predicted = {int(row["row_index"]): row for row in prediction["items"]}
            if len(predicted) != len(prediction["items"]):
                raise ValueError("Duplicate prediction row_index")
            if set(predicted) != {int(row["row_index"]) for row in teacher["items"]}:
                raise ValueError("Prediction and Teacher row_index sets must be identical")
            for row in teacher['items']:
                if not _prompts_match(predicted[int(row['row_index'])]['prompt'], row['prompt']):
                    raise ValueError(f"Prompt differs at {dataset}:{row['row_index']}")
            with progress(valid, desc=f"Evaluate {dataset}", position=1, leave=False) as prompt_bar:
                for row in prompt_bar:
                    actual = predicted[row["row_index"]]
                    if not _prompts_match(actual["prompt"], row["prompt"]):
                        raise ValueError(f"Prompt differs at {dataset}:{row['row_index']}")
                    labels, _, repairs = align_teacher(actual)
                    if repairs:
                        raise ValueError("Prediction JSON has invalid character offsets")
                    # Equal stripped prompts have the same ordered lexical gaps.
                    # Decode these labels on the Teacher text in quality_report so
                    # leading whitespace cannot shift chunk-span comparisons.
                    records.append(row)
                    scores.append(labels)
            file_bar.update(1)
    if not records:
        raise ValueError("No valid Teacher records to evaluate")
    return records, scores, audits, prediction_thresholds


def evaluate(args):
    from .reporting import evaluation_reports
    output = Path(args.output_json)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f'{output} exists; use --overwrite')
    records, scores, audits, prediction_thresholds = evaluation_data(
        args.prediction_json, args.teacher_json, getattr(args, 'pair_csv', None))
    samples = getattr(args, 'bootstrap_samples', 0)
    if samples < 0:
        raise ValueError('bootstrap_samples must be nonnegative')
    report = evaluation_reports(records, scores, exclude_prepared=getattr(args, 'exclude_prepared', None),
                                bootstrap_samples=samples, bootstrap_seed=getattr(args, 'bootstrap_seed', 42))
    report.pop("threshold")  # Inputs already contain hard, decoded boundaries.
    report["prediction_thresholds"] = prediction_thresholds
    report["evaluation_role"] = "agreement against provided Teacher; no threshold fitting"
    report["teacher_audits"] = audits
    write_json(output, report)
    return {"report": str(output), "micro": report["micro"], "macro": report["macro"]}


def predict(args):
    import numpy as np
    import torch
    from .model import SequenceSemanticChunker

    if min(args.batch_size, args.prompt_batch_size, args.num_threads) < 1:
        raise ValueError('Batch sizes/num_threads must be positive')
    torch.set_num_threads(args.num_threads)
    sources = [read_prompt_csv(path, args.prompt_column) for path in args.input_csv]
    stems = [source.stem for source, _ in sources]
    if len(stems) != len(set(stems)):
        raise ValueError('Input CSV basenames produce conflicting output filenames')
    output = Path(args.output_dir)
    targets = [output/(stem+suffix) for stem in stems for suffix in ('_chunks.json', '_boundaries.json')]
    if args.benchmark:
        targets.append(output/'performance.json')
    if not args.overwrite and any(p.exists() for p in targets):
        raise FileExistsError('Prediction outputs exist; use --overwrite')
    start = time.perf_counter()
    chunker = SequenceSemanticChunker.from_pretrained(args.checkpoint, device=args.device, threshold=args.threshold)
    synchronize(chunker.device)
    load_seconds = time.perf_counter()-start
    if args.benchmark:
        warmup = next((rows[:args.prompt_batch_size] for _, rows in sources if rows), [])
        if warmup:
            chunker.chunk_batch([r['prompt'] for r in warmup], args.batch_size)
        synchronize(chunker.device)
        if chunker.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(chunker.device)
    metadata = {'chunker': 'sequence_semantic_boundary', 'checkpoint': str(Path(args.checkpoint).resolve()),
                'threshold': chunker.threshold, 'threshold_overridden': args.threshold is not None,
                'encoder_identity': chunker.metadata, 'parameter_counts': chunker.student.parameter_counts(),
                'feature_version': chunker.student.feature_version,
                'preprocess_version': PREPROCESS_VERSION}
    durations, sizes, files, boundary_files = [], [], [], []
    for source, rows in sources:
        items, probabilities = [], []
        for start in progress(range(0, len(rows), args.prompt_batch_size), desc=f'Predict {source.name}', unit='batch'):
            batch = rows[start:start+args.prompt_batch_size]
            synchronize(chunker.device)
            before = time.perf_counter()
            scores = chunker.score([r['prompt'] for r in batch], args.batch_size)
            for row, values in zip(batch, scores):
                item = split_prompt(row['prompt'], [s >= chunker.threshold for s in values], row['row_index'])
                items.append(chunked_prompt_to_dict(item))
                probabilities.append({'row_index': row['row_index'], 'prompt': row['prompt'],
                                      'unit_spans': [[u.start, u.end] for u in lexical_units(row['prompt'])],
                                      'boundary_probabilities': values})
            synchronize(chunker.device)
            durations.append(time.perf_counter()-before)
            sizes.append(len(batch))
        path = output/(source.stem+'_chunks.json')
        sidecar = output/(source.stem+'_boundaries.json')
        common = {'version': 1, 'source_csv': str(source), 'prompt_column': args.prompt_column, 'metadata': metadata}
        write_json(path, {**common, 'items': items})
        write_json(sidecar, {**common, 'items': probabilities})
        files.append(str(path))
        boundary_files.append(str(sidecar))
    if args.benchmark:
        elapsed = sum(durations)
        import platform
        from .training import versions
        from .data import fingerprint
        write_json(output/'performance.json', {
            'device': str(chunker.device), 'dtype': 'float32', 'window_batch_size': args.batch_size,
            'prompt_batch_size': args.prompt_batch_size, 'parameter_counts': chunker.student.parameter_counts(),
            'num_threads': args.num_threads, 'versions': versions(), 'platform': platform.platform(),
            'device_name': torch.cuda.get_device_name(chunker.device) if chunker.device.type == 'cuda' else platform.machine(),
            'workload_fingerprint': fingerprint([r['prompt'] for _, rows in sources for r in rows]),
            'model_load_seconds': load_seconds, 'inference_seconds': elapsed, 'prompts': sum(sizes),
            'prompts_per_second': sum(sizes)/elapsed if elapsed else 0., 'measured_batches': len(durations),
            'batch_latency_seconds_p50': float(np.percentile(durations, 50)) if durations else None,
            'batch_latency_seconds_p95': float(np.percentile(durations, 95)) if durations else None,
            'timing_scope': 'Warm tokenization, alignment, Encoder, head, decoding; excludes file IO and model loading.',
            'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(chunker.device) if chunker.device.type == 'cuda' else None,
        })
    return {'outputs': files, 'boundary_outputs': boundary_files, 'prompts': sum(sizes)}
