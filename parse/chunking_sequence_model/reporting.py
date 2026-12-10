"""Overlap-aware reports and paired session/duplicate-group bootstrap."""

from collections import defaultdict
import random

from .data import load_prepared
from .metrics import aggregate, quality_report
from .progress import progress


def normalize_text(text):
    return ' '.join(text.split()).casefold()


def overlap_indices(records, prepared_path):
    prepared = load_prepared(prepared_path)
    known = {normalize_text(r['prompt']) for r in prepared['records']
             if r['split'] in ('train', 'validation')}
    return [i for i, r in enumerate(records) if normalize_text(r['prompt']) in known]


def grouped_indices(records):
    """Connected components of sessions and normalized duplicates, across sources."""
    parent = list(range(len(records)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, r in enumerate(records):
        keys = [('text', normalize_text(r['prompt']))]
        if 'group_id' in r:
            keys.append(('prepared_group', r['group_id']))
        elif 'session_id' in r:
            keys.append(('session', r['dataset'], r['session_id']))
        for key in keys:
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    groups = defaultdict(list)
    for i in range(len(records)):
        groups[find(i)].append(i)
    return list(groups.values())


def grouped_bootstrap(records, scores, threshold=0.5, *, baseline_scores=None,
                      samples=1000, seed=42):
    import numpy as np
    if samples < 1 or not records:
        raise ValueError('Bootstrap requires positive samples and nonempty records')
    if len(scores) != len(records) or (baseline_scores is not None and len(baseline_scores) != len(records)):
        raise ValueError('Bootstrap score count mismatch')
    datasets = sorted({r['dataset'] for r in records})
    groups = grouped_indices(records)
    # Resample by group within source-composition strata. This retains shared
    # duplicate/session groups and ensures every dataset is represented.
    strata = defaultdict(list)
    for i, indices in enumerate(groups):
        strata[tuple(sorted({records[j]['dataset'] for j in indices}))].append(i)
    def matrix(values):
        out = np.zeros((len(groups), len(datasets), 5), dtype=np.int64)
        for g, indices in enumerate(progress(groups, desc='Bootstrap group counts', unit='group')):
            for i in indices:
                c = aggregate([records[i]], [values[i]], threshold)['counts']
                out[g, datasets.index(records[i]['dataset'])] += [c['chunk_tp'], c['predicted_chunks'],
                    c['teacher_chunks'], c['exact'], c['prompts']]
        return out
    candidate = matrix(scores)
    baseline = matrix(baseline_scores) if baseline_scores is not None else None
    def metrics(counts):
        den = counts[:, 1]+counts[:, 2]
        macro = np.divide(2*counts[:, 0], den, out=np.zeros(len(datasets)), where=den != 0).mean()
        total = counts.sum(0)
        return np.array([macro, 2*total[0]/(total[1]+total[2]) if total[1]+total[2] else 0.,
                         total[3]/total[4] if total[4] else 0.])
    rng = random.Random(seed)
    draws = []
    for _ in progress(range(samples), desc='Grouped bootstrap', unit='replicate'):
        chosen = [rng.choice(indices) for indices in strata.values() for _ in indices]
        values = metrics(candidate[chosen].sum(0))
        if baseline is not None:
            values -= metrics(baseline[chosen].sum(0))
        draws.append(values)
    names = ('chunk_span_macro_f1', 'chunk_span_micro_f1', 'exact_prompt_rate')
    estimate = metrics(candidate.sum(0))
    if baseline is not None:
        estimate -= metrics(baseline.sum(0))
    draws = np.asarray(draws)
    return {'samples': samples, 'seed': seed, 'groups': len(groups),
            'strata': [{'datasets': list(key), 'groups': len(value)} for key, value in strata.items()],
            'paired': baseline is not None, 'confidence': 0.95,
            'grouping': 'provided sessions/prepared groups joined by normalized duplicate text; absent session pairs are row-independent',
            'metrics': {name: {'estimate': float(estimate[i]),
                               'lower': float(np.percentile(draws[:, i], 2.5)),
                               'upper': float(np.percentile(draws[:, i], 97.5))}
                        for i, name in enumerate(names)}}


def evaluation_reports(records, scores, threshold=0.5, *, exclude_prepared=None,
                       bootstrap_samples=0, bootstrap_seed=42):
    result = quality_report(records, scores, threshold)
    if bootstrap_samples:
        result['bootstrap'] = grouped_bootstrap(records, scores, threshold,
                                                samples=bootstrap_samples, seed=bootstrap_seed)
    if exclude_prepared:
        excluded = set(overlap_indices(records, exclude_prepared))
        keep = [i for i in range(len(records)) if i not in excluded]
        clean_rows, clean_scores = [records[i] for i in keep], [scores[i] for i in keep]
        result['overlap_exclusion'] = {'normalization': 'whitespace collapse and casefold',
            'excluded_prompts': len(excluded), 'retained_prompts': len(keep),
            'excluded_ids': [records[i]['id'] for i in sorted(excluded)]}
        result['without_training_overlap'] = quality_report(clean_rows, clean_scores, threshold)
        if bootstrap_samples and keep:
            result['without_training_overlap']['bootstrap'] = grouped_bootstrap(
                clean_rows, clean_scores, threshold, samples=bootstrap_samples, seed=bootstrap_seed)
    return result
