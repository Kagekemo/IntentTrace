"""Teacher agreement with explicit counts and common canonical spans."""

from collections import Counter, defaultdict
from bisect import bisect_left
import math

from .boundaries import lexical_units, split_prompt
from .progress import progress


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}


def aggregate(records, scores, threshold):
    if len(records) != len(scores):
        raise ValueError("Record/score count mismatch")
    counts = Counter(prompts=0, candidates=0, exact=0, count_error=0,
                     boundary_tp=0, boundary_fp=0, boundary_fn=0,
                     chunk_tp=0, chunk_fp=0, chunk_fn=0, teacher_chunks=0, predicted_chunks=0,
                     over_split_prompts=0, under_split_prompts=0, mixed_error_prompts=0,
                     same_count_wrong_prompts=0)
    gap_counts = {key: Counter(tp=0, fp=0, fn=0, candidates=0, positives=0)
                  for key in ('whitespace', 'punctuation')}
    for row, probabilities in zip(records, scores):
        truth = row["labels"]
        if len(truth) != len(probabilities):
            raise ValueError("Candidate/score count mismatch")
        if any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities):
            raise ValueError("Boundary probabilities must be finite and within [0, 1]")
        predicted = [p >= threshold for p in probabilities]
        units = lexical_units(row['prompt'])
        fp, fn = 0, 0
        for index, (expected, actual) in enumerate(zip(truth, predicted)):
            counts["boundary_tp"] += bool(expected and actual)
            counts["boundary_fp"] += bool(not expected and actual)
            counts["boundary_fn"] += bool(expected and not actual)
            fp += bool(not expected and actual)
            fn += bool(expected and not actual)
            gap = row['prompt'][units[index].end:units[index+1].start]
            c = gap_counts['punctuation' if any(not char.isspace() for char in gap) else 'whitespace']
            c['candidates'] += 1
            c['positives'] += expected
            c['tp'] += bool(expected and actual)
            c['fp'] += bool(not expected and actual)
            c['fn'] += bool(expected and not actual)
        output = split_prompt(row["prompt"], predicted)
        spans = {(c.start_char, c.end_char) for c in output.chunks}
        teacher = {tuple(span) for span in row["teacher_spans"]}
        counts["chunk_tp"] += len(spans & teacher)
        counts["chunk_fp"] += len(spans - teacher)
        counts["chunk_fn"] += len(teacher - spans)
        counts["prompts"] += 1
        counts["candidates"] += len(truth)
        counts["exact"] += spans == teacher
        counts["count_error"] += abs(len(spans) - len(teacher))
        counts["teacher_chunks"] += len(teacher)
        counts["predicted_chunks"] += len(spans)
        counts['over_split_prompts'] += len(spans) > len(teacher)
        counts['under_split_prompts'] += len(spans) < len(teacher)
        counts['mixed_error_prompts'] += bool(fp and fn)
        counts['same_count_wrong_prompts'] += len(spans) == len(teacher) and spans != teacher
    n = counts["prompts"]
    return {
        "counts": dict(counts),
        "boundary": prf(*(counts["boundary_" + k] for k in ("tp", "fp", "fn"))),
        "chunk_span": prf(*(counts["chunk_" + k] for k in ("tp", "fp", "fn"))),
        "exact_prompt_rate": counts["exact"] / n if n else 0.0,
        "chunk_count_mae": counts["count_error"] / n if n else 0.0,
        'over_split_rate': counts['over_split_prompts']/n if n else 0.,
        'under_split_rate': counts['under_split_prompts']/n if n else 0.,
        'gap_types': {key: {**prf(c['tp'], c['fp'], c['fn']),
                            'candidates': c['candidates'], 'positives': c['positives']}
                      for key, c in gap_counts.items()},
    }


def quality_report(records, scores, threshold):
    if len(records) != len(scores):
        raise ValueError('Record/score count mismatch')
    by_dataset = defaultdict(lambda: ([], []))
    for row, score in zip(records, scores):
        by_dataset[row["dataset"]][0].append(row)
        by_dataset[row["dataset"]][1].append(score)
    datasets = {key: aggregate(rows, values, threshold) for key, (rows, values) in by_dataset.items()}
    macro = {}
    for name in ("boundary", "chunk_span"):
        macro[name] = {metric: sum(d[name][metric] for d in datasets.values()) / len(datasets)
                       if datasets else 0.0 for metric in ("precision", "recall", "f1")}
    for metric in ("exact_prompt_rate", "chunk_count_mae"):
        macro[metric] = sum(d[metric] for d in datasets.values()) / len(datasets) if datasets else 0.0
    macro["dataset_denominator"] = len(datasets)
    label_sets = defaultdict(set)
    for row in records:
        label_sets[row['prompt']].add(tuple(row['labels']))
    strata = {}
    for name, conflicting in (('conflicting_text', True), ('consistent_text', False)):
        indices = [i for i, row in enumerate(records) if (len(label_sets[row['prompt']]) > 1) == conflicting]
        strata[name] = aggregate([records[i] for i in indices], [scores[i] for i in indices], threshold)
    return {"threshold": threshold, "datasets": datasets, "micro": aggregate(records, scores, threshold),
            'text_strata': strata,
            "macro": macro, "definitions": {
                "boundary": "Internal legal gaps only; precision=TP/(TP+FP), recall=TP/(TP+FN), F1=2TP/(2TP+FP+FN). Zero denominator gives 0.",
                "chunk_span": "Exact canonical (start_char,end_char) matches within each prompt; separators ignored only at selected boundaries.",
                "exact_prompt_rate": "Prompts with identical canonical chunk spans / all valid evaluated prompts.",
                "chunk_count_mae": "Sum absolute predicted-versus-Teacher chunk count error / all valid evaluated prompts.",
                "macro": "Equal-weight arithmetic mean over datasets present in this report.",
                'gap_types': 'Whitespace-only versus gaps containing punctuation; legal internal gaps only.',
                'over_split_rate': 'Prompts with more predicted chunks than Teacher / valid prompts (may also contain missed boundaries).',
                'text_strata': 'Exact raw text conflicts within this evaluated split only; no training labels are consulted.',
            }}


def _choose_boundary_threshold(records, scores, *, progress_position=0, method="exact"):
    """Select micro-F1 without repeatedly decoding every prompt's chunk spans.

    Exact search groups tied scores and visits every attainable prediction set.
    Within each interval, use the threshold closest to 0.5 (then the lower one).
    """
    if method not in {"exact", "grid"}:
        raise ValueError("threshold method must be exact or grid")
    if len(records) != len(scores):
        raise ValueError("Record/score count mismatch")
    grouped = defaultdict(lambda: [0, 0])
    for row, probabilities in zip(records, scores):
        if len(row["labels"]) != len(probabilities):
            raise ValueError("Candidate/score count mismatch")
        for label, value in zip(row["labels"], probabilities):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Boundary probabilities must be finite and within [0, 1]")
            if label not in (0, 1):
                raise ValueError("Boundary labels must be binary")
            grouped[value][int(label)] += 1
    values = sorted(grouped)
    positive_prefix, negative_prefix = [0], [0]
    for value in values:
        negative, positive = grouped[value]
        positive_prefix.append(positive_prefix[-1] + positive)
        negative_prefix.append(negative_prefix[-1] + negative)
    if method == "grid":
        candidates = [i / 100 for i in range(100)]
    else:
        # Predictions use p >= threshold: interval lower ends are exclusive.
        candidates = [min(upper, max(0.5, math.nextafter(values[i - 1], math.inf) if i else 0.0))
                      for i, upper in enumerate(values)]
        if not values or values[-1] < 1.0:
            candidates.append(max(0.5, math.nextafter(values[-1], math.inf)) if values else 0.5)
    best = None
    with progress(candidates, desc="Select boundary threshold", unit="threshold",
                  position=progress_position, leave=progress_position == 0) as bar:
        for threshold in bar:
            index = bisect_left(values, threshold)
            tp = positive_prefix[-1] - positive_prefix[index]
            fp = negative_prefix[-1] - negative_prefix[index]
            fn = positive_prefix[index]
            f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
            choice = (f1, -abs(threshold - 0.5), -threshold)
            if best is None or choice > best[0]:
                best = (choice, threshold, f1)
    return best[1], best[2]


SELECTION_METRICS = ('chunk-span-macro-f1', 'boundary-micro-f1')


def selection_key(report, objective='chunk-span-macro-f1'):
    if objective == 'boundary-micro-f1':
        return (report['micro']['boundary']['f1'],)
    if objective != 'chunk-span-macro-f1':
        raise ValueError(f'Unknown selection objective: {objective}')
    return (report['macro']['chunk_span']['f1'], report['micro']['exact_prompt_rate'],
            report['micro']['chunk_span']['f1'])


def choose_threshold(records, scores, *, progress_position=0, method='exact',
                     objective='boundary-micro-f1'):
    """Exact O(B log B) span sweep: remove tied cuts and union adjacent chunks.

    No repeated full-prompt decoding per threshold. Tie breaks follow
    selection_key, then distance to 0.5, then the smaller threshold.
    """
    if objective == 'boundary-micro-f1':
        return _choose_boundary_threshold(records, scores, progress_position=progress_position, method=method)
    if objective != 'chunk-span-macro-f1' or method != 'exact':
        raise ValueError('Chunk-span macro selection requires the exact method')
    if len(records) != len(scores) or not records:
        raise ValueError('Selection requires matching nonempty records/scores')
    events = defaultdict(list)
    states = []
    totals = defaultdict(lambda: [0, 0, 0])  # TP spans, predicted chunks, Teacher chunks
    exact = 0
    for index, (row, probabilities) in enumerate(zip(records, scores)):
        if len(row['labels']) != len(probabilities):
            raise ValueError('Candidate/score count mismatch')
        units = lexical_units(row['prompt'])
        if len(probabilities) != max(0, len(units)-1):
            raise ValueError('Legal gap/score count mismatch')
        truth = {tuple(s) for s in row['teacher_spans']}
        tp = sum((u.start, u.end) in truth for u in units)
        states.append({'parent': list(range(len(units))), 'lo': list(range(len(units))),
                       'hi': list(range(len(units))), 'units': units, 'truth': truth,
                       'tp': tp, 'pred': len(units), 'dataset': row['dataset']})
        totals[row['dataset']][0] += tp
        totals[row['dataset']][1] += len(units)
        totals[row['dataset']][2] += len(truth)
        exact += tp == len(units) == len(truth)
        for gap, (label, value) in enumerate(zip(row['labels'], probabilities)):
            if label not in (0, 1) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Invalid hard label/boundary probability')
            events[value].append((index, gap))

    def find(state, unit):
        parent = state['parent']
        while parent[unit] != unit:
            parent[unit] = parent[parent[unit]]
            unit = parent[unit]
        return unit

    def span(state, root):
        return (state['units'][state['lo'][root]].start, state['units'][state['hi'][root]].end)

    def key():
        macro = sum(2*tp/(pred+teacher) if pred+teacher else 0.
                    for tp, pred, teacher in totals.values())/len(totals)
        tp, pred, teacher = (sum(v[i] for v in totals.values()) for i in range(3))
        return (macro, exact/len(records), 2*tp/(pred+teacher) if pred+teacher else 0.)

    values = sorted(events)
    threshold = min(values[0], 0.5) if values else 0.5
    best = (key()+(-abs(threshold-0.5), -threshold), threshold)
    with progress(values, desc='Select chunk-span threshold', unit='score', position=progress_position,
                  leave=progress_position == 0) as bar:
        for position, value in enumerate(bar):
            if value == 1.:
                break  # p >= threshold cannot remove scores of exactly one.
            for index, gap in events[value]:
                state = states[index]
                old_exact = state['tp'] == state['pred'] == len(state['truth'])
                left, right = find(state, gap), find(state, gap+1)
                delta = -int(span(state, left) in state['truth'])-int(span(state, right) in state['truth'])
                state['parent'][right] = left
                state['hi'][left] = state['hi'][right]
                delta += int(span(state, left) in state['truth'])
                state['tp'] += delta
                state['pred'] -= 1
                totals[state['dataset']][0] += delta
                totals[state['dataset']][1] -= 1
                exact += int(state['tp'] == state['pred'] == len(state['truth']))-int(old_exact)
            lower = math.nextafter(value, math.inf)
            upper = values[position+1] if position+1 < len(values) else 1.
            threshold = min(upper, max(0.5, lower))
            choice = key()+(-abs(threshold-0.5), -threshold)
            if choice > best[0]:
                best = (choice, threshold)
    return best[1], best[0][0]
