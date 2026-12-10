"""Explicit weighted boundary/Prompt BCE and end-to-end Student optimization."""

from collections import Counter
from contextlib import contextmanager
import importlib.metadata
import math
from pathlib import Path
import random
import shutil
import tempfile

import torch
from torch.nn import functional as F

from .data import audit_identity, load_prepared, records_fingerprint, write_json
from .encoding import build_windows
from .metrics import choose_threshold, quality_report, selection_key
from .objectives import training_supervision, window_supervision
from .model import SequenceSemanticChunker, score_windows
from .progress import progress, log_message


def selected_records(prepared, split, limit=None, seed=42):
    rows = [r for r in prepared['records'] if r['split'] == split]
    if limit is not None:
        if limit < 1:
            raise ValueError('Prompt limits must be positive')
        indices = sorted(random.Random(seed).sample(range(len(rows)), min(limit, len(rows))))
        rows = [rows[i] for i in indices]
    if not rows:
        raise ValueError(f'No {split} records')
    return rows


def class_weight(records, value='auto'):
    counts = Counter(y for r in records for y in r['labels'])
    if set(counts) != {0, 1} or not all(counts.values()):
        raise ValueError('Training boundaries must contain both positive and negative labels')
    weight = counts[0]/counts[1] if value == 'auto' else float(value)
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError('pos_weight must be auto or finite and positive')
    return weight, {'negative': counts[0], 'positive': counts[1], 'source': str(value)}


def loss_sum(logits, labels, weight, label_smoothing=0., coefficients=None):
    targets = torch.as_tensor(labels, dtype=logits.dtype, device=logits.device)
    if logits.shape != targets.shape or not targets.numel():
        raise ValueError('Loss requires matching nonempty boundary logits and labels')
    if not torch.isfinite(targets).all() or ((targets < 0) | (targets > 1)).any():
        raise ValueError('Training targets must be finite probabilities')
    if not math.isfinite(label_smoothing) or not 0 <= label_smoothing < 1:
        raise ValueError('label_smoothing must be finite and in [0,1)')
    if label_smoothing:
        targets = targets * (1 - label_smoothing) + label_smoothing / 2
    losses = F.binary_cross_entropy_with_logits(logits, targets,
            pos_weight=logits.new_tensor(weight), reduction='none')
    if coefficients is not None:
        coefficients = logits.new_tensor(coefficients)
        if coefficients.shape != losses.shape or not torch.isfinite(coefficients).all() or (coefficients <= 0).any():
            raise ValueError('Loss coefficients must be finite, positive and aligned')
        losses = losses*coefficients
    return losses.sum()


def check_finite_parameters(student):
    for name, parameter in student.named_parameters():
        if not torch.isfinite(parameter).all():
            raise FloatingPointError(f'Nonfinite parameter: {name}')


def optimizer_step(student, optimizer, max_grad_norm):
    # Infinity disables clipping, not finite-gradient checks.
    torch.nn.utils.clip_grad_norm_(student.parameters(), max_grad_norm if max_grad_norm else math.inf,
                                  error_if_nonfinite=True, foreach=False)
    optimizer.step()
    check_finite_parameters(student)


@contextmanager
def run_lock(directory):
    path = Path(directory)/'.run.lock'
    try:
        with path.open('x') as stream:
            import os
            stream.write(str(os.getpid()))
    except FileExistsError:
        raise FileExistsError(f'{path} exists; another writer may be active') from None
    try:
        yield
    finally:
        path.unlink()


def save_best(chunker, output):
    staging = Path(tempfile.mkdtemp(prefix='.best-stage-', dir=output))
    destination, backup = output/'best', output/'.previous-best'
    try:
        chunker.save_pretrained(staging)
        if backup.exists():
            raise FileExistsError(f'Recover existing backup before continuing: {backup}')
        if destination.exists():
            destination.rename(backup)
        try:
            staging.rename(destination)
        except BaseException:
            if backup.exists():
                backup.rename(destination)
            raise
        if backup.exists():
            shutil.rmtree(backup)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def versions():
    return {name: importlib.metadata.version(name) for name in
            ('torch', 'transformers', 'huggingface-hub', 'tokenizers', 'safetensors')}


def validate_args(args):
    for name in ('batch_size', 'gradient_accumulation_steps', 'epochs', 'patience', 'width', 'num_threads'):
        if getattr(args, name) < 1:
            raise ValueError(f'{name} must be positive')
    for name in ('encoder_learning_rate', 'head_learning_rate'):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and positive')
    for name in ('weight_decay', 'max_grad_norm'):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            raise ValueError(f'{name} must be finite and nonnegative')
    if not 0 <= args.warmup_ratio < 1 or not 0 <= args.dropout < 1:
        raise ValueError('Invalid warmup_ratio/dropout')
    if not math.isfinite(args.label_smoothing) or not 0 <= args.label_smoothing < 1:
        raise ValueError('label_smoothing must be finite and in [0,1)')
    if not math.isfinite(args.early_stopping_min_delta) or args.early_stopping_min_delta < 0:
        raise ValueError('early_stopping_min_delta must be finite and nonnegative')


def train(args):
    validate_args(args)
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(f'{output} is not empty; use a new directory or --overwrite')
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        return _train(args, output)


def _train(args, output):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.num_threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    prepared = load_prepared(args.prepared)
    training = selected_records(prepared, 'train', args.max_train_prompts, args.sample_seed)
    validation = selected_records(prepared, 'validation', args.max_validation_prompts, args.sample_seed)
    import json
    reference = (json.loads(Path(args.reference_training_config).read_text())
                 if args.reference_training_config else None)
    reference_prepared = load_prepared(args.reference_prepared) if args.reference_prepared else None
    identity = audit_identity(prepared, reference, reference_prepared)
    if identity['status'] == 'content_mismatch':
        raise ValueError('Reference prepared labels/content/splits differ')
    # A full matched rerun against old artifacts requires actual label identity.
    if reference is not None and not identity['labels_verified'] and args.max_train_prompts is None:
        raise ValueError('Remote labels are unverified; provide --reference-prepared or use a freshly matched local baseline')
    targets, coefficients, supervision = training_supervision(
        training, reduction=args.loss_reduction, source_weighting=args.source_weighting,
        duplicate_weighting=args.duplicate_weighting, conflict_targets=args.conflict_targets)
    weight, counts = class_weight(training, args.pos_weight)
    chunker = SequenceSemanticChunker.from_backbone(
        args.backbone, model_path=args.model_path, revision=args.revision,
        local_files_only=args.local_files_only, cache_dir=args.cache_dir,
        device=args.device, max_length=args.max_length, overlap=args.overlap,
        width=args.width, dropout=args.dropout, feature_version=args.feature_version)
    student = chunker.student
    training_windows = build_windows(training, chunker.tokenizer, args.max_length, args.overlap,
                                    include_features=args.feature_version == 'relational-v2')
    validation_windows = build_windows(validation, chunker.tokenizer, args.max_length, args.overlap,
                                      include_features=args.feature_version == 'relational-v2')
    if not validation_windows:
        raise ValueError('Validation requires internal boundary candidates for F1 selection')
    config = {**vars(args), 'versions': versions(), 'device_resolved': str(chunker.device),
              'data_fingerprint': prepared['fingerprint'], 'encoder_identity': chunker.metadata,
              'loss': 'weighted_bce_with_logits_'+args.loss_reduction+'_mean', 'positive_class_weight': weight,
              'training_targets': ('duplicate_boundary_frequency' if args.conflict_targets else
                                   'binary_label_smoothing' if args.label_smoothing else 'hard_teacher_labels'),
              'supervision': supervision, 'data_identity': identity,
              'records_fingerprint': records_fingerprint(prepared['records']),
              'validation_targets': 'hard_teacher_labels',
              'class_counts': counts, 'parameter_counts': student.parameter_counts(),
              'train_ids': [r['id'] for r in training], 'validation_ids': [r['id'] for r in validation],
              'train_windows': len(training_windows), 'validation_windows': len(validation_windows),
              'window_ownership': 'max_min_context_then_earliest', 'precision': 'float32'}
    write_json(output/'training_config.json', config)
    optimizer = torch.optim.AdamW([
        {'params': student.encoder.parameters(), 'lr': args.encoder_learning_rate},
        {'params': student.head.parameters(), 'lr': args.head_learning_rate}], weight_decay=args.weight_decay)
    batches_per_epoch = math.ceil(len(training_windows)/args.batch_size)
    total_steps = math.ceil(batches_per_epoch/args.gradient_accumulation_steps)*args.epochs
    warmup_steps = math.ceil(total_steps*args.warmup_ratio)

    def lr_factor(step):
        if warmup_steps and step < warmup_steps:
            return (step+1)/warmup_steps
        return max(0., (total_steps-step)/max(1, total_steps-warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    history, best_key, best_epoch, stale, best_report = [], None, 0, 0, None
    patience_score = -math.inf
    stage, epoch, step_index, active_ids = 'initialization', 0, 0, []
    try:
        check_finite_parameters(student)
        for epoch in range(1, args.epochs+1):
            student.train()
            order = list(range(len(training_windows)))
            random.Random(args.seed+epoch).shuffle(order)
            batches = [[training_windows[i] for i in order[start:start+args.batch_size]]
                       for start in range(0, len(order), args.batch_size)]
            total_loss, total_mass = 0., 0.
            iterator = range(0, len(batches), args.gradient_accumulation_steps)
            for step_index in progress(iterator, desc=f'Train epoch {epoch}', unit='step'):
                stage = 'train'
                group = batches[step_index:step_index+args.gradient_accumulation_steps]
                denominator = sum(coefficients[w.record_index]*len(w.gaps) for batch in group for w in batch)
                active_ids = sorted({training[w.record_index]['id'] for batch in group for w in batch})
                optimizer.zero_grad(set_to_none=True)
                for batch in group:
                    logits = student(batch, chunker.tokenizer)
                    labels, boundary_coefficients = window_supervision(batch, targets, coefficients)
                    value = loss_sum(logits, labels, weight, args.label_smoothing, boundary_coefficients)
                    if not torch.isfinite(value):
                        raise FloatingPointError('Nonfinite training loss')
                    (value/denominator).backward()
                    total_loss += value.detach().item()
                    total_mass += sum(boundary_coefficients)
                optimizer_step(student, optimizer, args.max_grad_norm)
                scheduler.step()
            stage, active_ids = 'validation', [r['id'] for r in validation]
            scores, val_loss = score_windows(student, chunker.tokenizer, validation, validation_windows,
                                             args.batch_size, return_loss=True, pos_weight=weight)
            threshold, selection_score = choose_threshold(validation, scores, objective=args.selection_metric)
            report = quality_report(validation, scores, threshold)
            report['evaluation_role'] = 'validation Teacher agreement; used for threshold and checkpoint selection'
            selection_score = selection_key(report, args.selection_metric)[0]
            entry = {'epoch': epoch, 'train_loss': total_loss/total_mass,
                     'validation_loss': val_loss, 'validation_boundary_f1': report['micro']['boundary']['f1'],
                     'selection_metric': args.selection_metric, 'selection_score': selection_score,
                     'validation_chunk_span_macro_f1': report['macro']['chunk_span']['f1'],
                     'threshold': threshold, 'learning_rates': scheduler.get_last_lr(),
                     'validation_boundary_precision': report['micro']['boundary']['precision'],
                     'validation_boundary_recall': report['micro']['boundary']['recall'],
                     'validation_chunk_span_f1': report['micro']['chunk_span']['f1'],
                     'validation_exact_prompt_rate': report['micro']['exact_prompt_rate'],
                     'validation_dataset_boundary_f1': {
                         name: result['boundary']['f1'] for name, result in report['datasets'].items()}}
            history.append(entry)
            current_key = selection_key(report, args.selection_metric)
            if best_key is None or current_key > best_key:
                best_key, best_epoch, best_report = current_key, epoch, report
                chunker.threshold = threshold
                chunker.metadata.update({'epoch': epoch, 'data_fingerprint': prepared['fingerprint'],
                                         'records_fingerprint': config['records_fingerprint'],
                                         'selection_metric': args.selection_metric, 'selection_score': selection_score,
                                         'positive_class_weight': weight, 'versions': versions()})
                stage = 'save_best'
                save_best(chunker, output)
                write_json(output/'validation_report.json', report)
                write_json(output/'validation_boundaries.json', {
                    'evaluation_role': 'validation only; used for model selection',
                    'threshold': threshold, 'selection_metric': args.selection_metric,
                    'items': [{'id': row['id'], 'boundary_probabilities': values}
                              for row, values in zip(validation, scores)]})
            if selection_score > patience_score + args.early_stopping_min_delta:
                patience_score, stale = selection_score, 0
            else:
                stale += 1
            write_json(output/'training_history.json', history)
            log_message(f"epoch={epoch} loss={entry['train_loss']:.5f} "
                        f"val_loss={entry['validation_loss']:.5f} {args.selection_metric}={selection_score:.5f} threshold={threshold:.5f}")
            if stale >= args.patience:
                break
    except (FloatingPointError, RuntimeError) as error:
        write_json(output/'training_failure.json', {
            'error': str(error), 'stage': stage, 'epoch': epoch, 'batch_offset': step_index,
            'prompt_ids': active_ids, 'device': str(chunker.device), 'versions': versions(),
            'learning_rates': scheduler.get_last_lr(), 'max_grad_norm': args.max_grad_norm,
            'best_epoch': best_epoch})
        raise
    summary = {'checkpoint': str((output/'best').resolve()), 'epochs_completed': len(history),
               'best_epoch': best_epoch, 'best_validation_f1': best_report['micro']['boundary']['f1'],
               'selection_metric': args.selection_metric, 'best_selection_score': best_key[0],
               'train_prompts': len(training), 'validation_prompts': len(validation),
               'train_boundary_count': counts['positive']+counts['negative'],
               'validation_boundary_count': best_report['micro']['counts']['candidates'],
               'positive_class_weight': weight, 'parameter_counts': student.parameter_counts(),
               'versions': versions(), 'data_fingerprint': prepared['fingerprint'],
               'evaluation_role': 'Teacher agreement, not human ground-truth quality'}
    write_json(output/'training_summary.json', summary)
    (output/'training_failure.json').unlink(missing_ok=True)
    return summary
