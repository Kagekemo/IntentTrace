"""Bounded ablations, portable identity audits, and fixed-prediction comparisons."""

import gc
import json
from pathlib import Path
import platform
import statistics
import time

from .data import audit_identity, fingerprint, load_prepared, write_json
from .inference import evaluation_data, read_prompt_csv, synchronize
from .progress import log_message, progress
from .reporting import evaluation_reports, grouped_bootstrap, overlap_indices


def output_available(path, overwrite=False):
    if Path(path).exists() and not overwrite:
        raise FileExistsError(f'{path} exists; use a fresh output or --overwrite')


def audit_data(args):
    output_available(args.output_json, args.overwrite)
    prepared = load_prepared(args.prepared)
    ref = json.loads(Path(args.reference_training_config).read_text()) if args.reference_training_config else None
    previous = load_prepared(args.reference_prepared) if args.reference_prepared else None
    report = audit_identity(prepared, ref, previous)
    write_json(args.output_json, report)
    return report


def compare_predictions(args):
    output_available(args.output_json, args.overwrite)
    rows, baseline, audits, thresholds = evaluation_data(args.baseline_json, args.teacher_json, args.pair_csv)
    other, candidate, _, other_thresholds = evaluation_data(args.candidate_json, args.teacher_json, args.pair_csv)
    if rows != other:
        raise ValueError('Comparison must use identical Teacher rows and groups')
    report = {'evaluation_role': 'fixed predictions; no threshold or configuration fitting',
              'baseline': evaluation_reports(rows, baseline, exclude_prepared=args.exclude_prepared),
              'candidate': evaluation_reports(rows, candidate, exclude_prepared=args.exclude_prepared),
              'paired_bootstrap': grouped_bootstrap(rows, candidate, baseline_scores=baseline,
                  samples=args.bootstrap_samples, seed=args.bootstrap_seed),
              'teacher_audits': audits, 'baseline_thresholds': thresholds, 'candidate_thresholds': other_thresholds}
    if args.exclude_prepared:
        excluded = set(overlap_indices(rows, args.exclude_prepared))
        keep = [i for i in range(len(rows)) if i not in excluded]
        if keep:
            report['without_training_overlap_bootstrap'] = grouped_bootstrap(
                [rows[i] for i in keep], [candidate[i] for i in keep], baseline_scores=[baseline[i] for i in keep],
                samples=args.bootstrap_samples, seed=args.bootstrap_seed)
    write_json(args.output_json, report)
    return {'report': args.output_json, 'paired_bootstrap': report['paired_bootstrap']}


def acceptance(reference, previous, candidate):
    checks = {
        'primary_improved': candidate['macro']['chunk_span']['f1'] > previous['macro']['chunk_span']['f1'],
        'micro_guard': candidate['micro']['chunk_span']['f1'] >= reference['micro']['chunk_span']['f1']-0.005,
        'dataset_guard': set(candidate['datasets']) == set(reference['datasets']) and all(
            candidate['datasets'][d]['chunk_span']['f1'] >= reference['datasets'][d]['chunk_span']['f1']-0.01
            for d in reference['datasets']),
    }
    return {'accepted': all(checks.values()), 'checks': checks}


def run_ablations(args):
    from .cli import parser
    from .training import run_lock, train, selected_records
    root = Path(args.output_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError('Ablations require a fresh directory (one writer, no implicit reuse)')
    root.mkdir(parents=True, exist_ok=True)
    prepared = load_prepared(args.prepared)
    ref = json.loads(Path(args.reference_training_config).read_text()) if args.reference_training_config else None
    previous_prepared = load_prepared(args.reference_prepared) if args.reference_prepared else None
    identity = audit_identity(prepared, ref, previous_prepared)
    if identity['status'] == 'content_mismatch' or (args.full and ref and not identity['labels_verified']):
        write_json(root/'data_identity.json', identity)
        raise ValueError('Unverified remote content; supply actual --reference-prepared or omit reference and train a fresh matched baseline')
    base = dict(selection_metric='boundary-micro-f1', pos_weight='auto', loss_reduction='boundary',
                source_weighting='none', duplicate_weighting=False, conflict_targets=False,
                feature_version='adjacent-v1')
    report = {'scope': 'full-data training' if args.full else '64 train / 32 validation / 1 epoch; pipeline validation only',
              'data_identity': identity, 'runs': [], 'seeds': [42, 17, 2026] if args.replicate else [42],
              'acceptance': 'validation macro span F1 increases; micro drop <=0.005 and per-source drop <=0.01 versus matched baseline',
              'test_used_for_selection': False}
    def run(name, config, seed=42):
        argv = ['train', '--backbone', 'minilm-l6', '--prepared', args.prepared, '--cache-dir', args.cache_dir,
                '--local-files-only', '--output-dir', str(root/name), '--device', args.device,
                '--weight-decay', '0.05', '--label-smoothing', '0.05', '--dropout', '0.2',
                '--early-stopping-min-delta', '0.0005', '--seed', str(seed), '--sample-seed', '42',
                '--progress', args.progress]
        if args.model_path:
            argv += ['--model-path', args.model_path]
        if args.reference_training_config:
            argv += ['--reference-training-config', args.reference_training_config]
        if args.reference_prepared:
            argv += ['--reference-prepared', args.reference_prepared]
        if not args.full:
            argv += ['--epochs', '1', '--max-train-prompts', '64', '--max-validation-prompts', '32', '--batch-size', '2']
        for key, value in config.items():
            if isinstance(value, bool):
                if value:
                    argv.append('--'+key.replace('_', '-'))
            else:
                argv += ['--'+key.replace('_', '-'), str(value)]
        summary = train(parser().parse_args(argv))
        result = json.loads((root/name/'validation_report.json').read_text())
        report['runs'].append({'name': name, 'seed': seed, 'config': dict(config),
                               'summary': summary, 'validation': result})
        write_json(root/'ablation_report.json', report)
        gc.collect()
        return result
    with run_lock(root):
        reference = run('baseline-seed42', base)
        current_report, current_config, winner = reference, dict(base), 'baseline-seed42'
        stages = [('A-selection', {'selection_metric': 'chunk-span-macro-f1'}),
                  ('B-pos-weight', {'pos_weight': 1.}),
                  ('C1-prompt-mean', {'loss_reduction': 'prompt'}),
                  ('C2-source-weight', {'source_weighting': 'sqrt-inverse'}),
                  ('D1-duplicate-weight', {'duplicate_weighting': True}),
                  ('D2-conflict-targets', {'conflict_targets': True}),
                  ('E-relational-head', {'feature_version': 'relational-v2'})]
        for name, change in stages:
            candidate_config = {**current_config, **change, 'selection_metric': 'chunk-span-macro-f1'}
            candidate = run(name+'-seed42', candidate_config)
            decision = acceptance(reference, current_report, candidate)
            if name == 'E-relational-head':
                # Both quality and measured resource constraints must pass.
                import csv
                from types import SimpleNamespace
                validation = selected_records(prepared, 'validation', 32, 42)
                workload = root/'resource_workload.csv'
                with workload.open('w', newline='', encoding='utf-8') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['prompt'])
                    writer.writerows([r['prompt']] for r in validation)
                resource = benchmark(SimpleNamespace(baseline=str(root/'baseline-seed42/best'),
                    candidate=str(root/(name+'-seed42')/'best'), input_csv=[str(workload)],
                    prompt_column='prompt', max_prompts=32, prompt_batch_size=32, repeats=5,
                    device=args.device, batch_size=8, num_threads=4, overwrite=False,
                    output_json=str(root/'E-resource-comparison.json')))
                decision['resource'] = resource
                decision['accepted'] = decision['accepted'] and resource['acceptance']['passed']
            report['runs'][-1]['decision'] = decision
            if decision['accepted']:
                current_report, current_config, winner = candidate, candidate_config, name+'-seed42'
            report['winner'] = winner
            report['winner_config'] = current_config
            write_json(root/'ablation_report.json', report)
        if args.replicate:
            for seed in (17, 2026):
                run(f'baseline-seed{seed}', base, seed)
                run(f'winner-seed{seed}', current_config, seed)
            baseline_values = [r['validation']['macro']['chunk_span']['f1'] for r in report['runs']
                               if r['name'].startswith('baseline-')]
            winner_values = [current_report['macro']['chunk_span']['f1']]+[
                r['validation']['macro']['chunk_span']['f1'] for r in report['runs'] if r['name'].startswith('winner-')]
            report['replication'] = {label: {'mean': statistics.mean(values), 'std': statistics.stdev(values),
                                              'values': values}
                                     for label, values in [('baseline', baseline_values), ('winner', winner_values)]}
        validation = selected_records(prepared, 'validation', None if args.full else 32, 42)
        def hard_scores(name):
            payload = json.loads((root/name/'validation_boundaries.json').read_text())
            by_id = {r['id']: r['boundary_probabilities'] for r in payload['items']}
            return [[int(p >= payload['threshold']) for p in by_id[row['id']]] for row in validation]
        report['validation_paired_bootstrap'] = grouped_bootstrap(validation, hard_scores(winner),
            baseline_scores=hard_scores('baseline-seed42'), samples=1000, seed=42)
        report['bootstrap_role'] = 'validation data used for configuration selection; descriptive interval only'
        write_json(root/'ablation_report.json', report)
    return {'report': str(root/'ablation_report.json'), 'winner': winner, 'scope': report['scope']}


def benchmark(args):
    import numpy as np
    import torch
    from .model import SequenceSemanticChunker
    from .training import versions
    output_available(args.output_json, args.overwrite)
    torch.set_num_threads(args.num_threads)
    prompts = [r['prompt'] for path in args.input_csv for r in read_prompt_csv(path, args.prompt_column)[1]][:args.max_prompts]
    if not prompts:
        raise ValueError('Benchmark requires nonempty workload')
    models = [SequenceSemanticChunker.from_pretrained(path, device=args.device)
              for path in (args.baseline, args.candidate)]
    if models[0].device != models[1].device or (models[0].max_length, models[0].overlap) != (models[1].max_length, models[1].overlap):
        raise ValueError('Benchmarks require identical device and window policy')
    batches = [prompts[i:i+args.prompt_batch_size] for i in range(0, len(prompts), args.prompt_batch_size)]
    for model in models:
        for batch in batches:
            model.chunk_batch(batch, args.batch_size)
        synchronize(model.device)
    durations = [[], []]
    peaks = [None, None]
    for repeat in progress(range(args.repeats), desc='Compare latency', unit='repeat'):
        for index in ((0, 1) if repeat%2 == 0 else (1, 0)):
            model = models[index]
            if model.device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(model.device)
            synchronize(model.device)
            start = time.perf_counter()
            for batch in batches:
                model.chunk_batch(batch, args.batch_size)
            synchronize(model.device)
            durations[index].append(time.perf_counter()-start)
            if model.device.type == 'cuda':
                peaks[index] = max(peaks[index] or 0, torch.cuda.max_memory_allocated(model.device))
    ratio = statistics.median(durations[1])/statistics.median(durations[0])
    parameters = [m.student.parameter_counts() for m in models]
    added = parameters[1]['total']-parameters[0]['total']
    device = models[0].device
    report = {'platform': platform.platform(), 'device': str(device),
        'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.machine(),
        'versions': versions(), 'dtype': 'float32', 'num_threads': args.num_threads,
        'workload_fingerprint': fingerprint(prompts), 'prompts': len(prompts), 'repeats': args.repeats,
        'window_batch_size': args.batch_size, 'prompt_batch_size': args.prompt_batch_size,
        'window_policy': {'max_length': models[0].max_length, 'overlap': models[0].overlap},
        'checkpoints': [str(Path(p).resolve()) for p in (args.baseline, args.candidate)],
        'timing_scope': 'warm tokenization, alignment, Encoder, head and chunk decoding; file IO/model loading excluded',
        'results': {label: {'seconds': values, 'median_seconds': statistics.median(values),
                            'p95_seconds': float(np.percentile(values, 95)),
                            'prompts_per_second': len(prompts)/statistics.median(values),
                            'parameter_counts': parameters[i], 'cuda_peak_allocated_bytes': peaks[i]}
                    for i, (label, values) in enumerate(zip(('baseline', 'candidate'), durations))},
        'latency_ratio': ratio, 'added_parameters': added,
        'acceptance': {'parameter_budget_passed': added <= 500000, 'latency_budget_passed': ratio <= 1.10,
                       'passed': added <= 500000 and ratio <= 1.10},
        'memory_scope': 'both checkpoints resident; CUDA peaks are process allocation, not isolated model residency'}
    write_json(args.output_json, report)
    return {'report': args.output_json, 'latency_ratio': ratio, 'acceptance': report['acceptance']}
