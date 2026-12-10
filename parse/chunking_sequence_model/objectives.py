"""Training-only soft targets and explicit weighted-loss denominators."""

from collections import Counter, defaultdict
import math


def training_supervision(records, *, reduction='boundary', source_weighting='none',
                         duplicate_weighting=False, conflict_targets=False):
    if reduction not in ('boundary', 'prompt') or source_weighting not in ('none', 'sqrt-inverse'):
        raise ValueError('Unsupported loss reduction/source weighting')
    sources = Counter(r['dataset'] for r in records)
    groups = defaultdict(list)
    for index, row in enumerate(records):
        if row.get('split', 'train') != 'train':
            raise ValueError('Supervision may only be derived from training records')
        groups[row['prompt']].append(index)
    targets = [list(r['labels']) for r in records]
    occurrence = [1.]*len(records)
    conflict_keys = 0
    for indices in groups.values():
        labels = [records[i]['labels'] for i in indices]
        if len({len(y) for y in labels}) != 1:
            raise ValueError('Identical prompts have incompatible legal gaps')
        conflict_keys += len({tuple(y) for y in labels}) > 1
        soft = [sum(values)/len(values) for values in zip(*labels)]
        for index in indices:
            if duplicate_weighting:
                occurrence[index] = 1./len(indices)
            if conflict_targets:
                targets[index] = list(soft)
    source_weights = {d: 1./math.sqrt(n) if source_weighting == 'sqrt-inverse' else 1.
                      for d, n in sources.items()}
    masses, coefficients = [], []
    for index, row in enumerate(records):
        count = len(row['labels'])
        weight = source_weights[row['dataset']]*occurrence[index]
        # Summing coefficients across all owned windows gives exactly one
        # weighted prompt (prompt reduction) or weighted boundary mass.
        coefficient = weight/count if reduction == 'prompt' and count else weight
        coefficients.append(coefficient)
        masses.append(coefficient*count)
    return targets, coefficients, {
        'reduction': reduction, 'source_weighting': source_weighting,
        'source_prompt_counts': dict(sources), 'source_weights': source_weights,
        'duplicate_weighting': duplicate_weighting, 'conflict_targets': conflict_targets,
        'exact_text_keys': len(groups), 'conflicting_exact_text_keys': conflict_keys,
        'effective_loss_mass': sum(masses),
        'denominator': 'sum of boundary coefficients in each accumulated optimizer update',
        'targets_source': 'selected training records only; original records are unchanged',
    }


def window_supervision(windows, targets, coefficients):
    return ([targets[w.record_index][gap] for w in windows for gap in w.gaps],
            [coefficients[w.record_index] for w in windows for gap in w.gaps])
