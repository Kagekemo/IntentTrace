"""Token/word alignment and unique ownership of gaps across overflow windows.

Only integer tokenization/alignment data is cached. Hidden states always retain
the computation graph during training.
"""

from dataclasses import dataclass, field
import json

from .boundaries import gap_features, lexical_units
from .progress import progress


@dataclass
class Window:
    input_ids: list[int]
    record_index: int
    gaps: list[int] = field(default_factory=list)
    pairs: list[tuple[list[int], list[int]]] = field(default_factory=list)
    labels: list[int] = field(default_factory=list)
    neighborhoods: list[list[list[int]]] = field(default_factory=list)
    gap_features: list[list[float]] = field(default_factory=list)


def tokenize_units(tokenizer, prompt, units):
    encoded = tokenizer(prompt, add_special_tokens=False, truncation=False,
                        return_offsets_mapping=True, verbose=False)
    ids, offsets = list(encoded['input_ids']), list(encoded['offset_mapping'])

    def align():
        return [[i for i, (a, b) in enumerate(offsets) if a < u.end and b > u.start]
                for u in units]

    missing = [u for u, indices in zip(units, align()) if not indices]
    for unit in missing:
        normalizer = tokenizer.backend_tokenizer.normalizer
        text = prompt[unit.start:unit.end]
        if normalizer is None or normalizer.normalize_str(text) != '':
            raise ValueError(f'Tokenizer omitted content at ({unit.start}, {unit.end}): {text!r}')
        if tokenizer.unk_token_id is None:
            raise ValueError('Tokenizer requires UNK for normalization-erased units')
        position = next((i for i, (a, _) in enumerate(offsets) if a >= unit.end), len(ids))
        ids.insert(position, tokenizer.unk_token_id)
        offsets.insert(position, (unit.start, unit.end))
    return ids, align()


def plan_windows(unit_tokens, token_count, capacity, overlap):
    if capacity < 2 or not 0 <= overlap < capacity:
        raise ValueError('Invalid window capacity/overlap')
    windows, first = [], 0
    while first < len(unit_tokens):
        start = 0 if first == 0 else min(unit_tokens[first])
        last = first
        while last + 1 < len(unit_tokens) and max(unit_tokens[last + 1]) + 1 - start <= capacity:
            last += 1
        end = max(unit_tokens[last]) + 1
        if end - start > capacity:
            raise ValueError('A whole lexical unit exceeds window capacity')
        if last == first and last + 1 < len(unit_tokens):
            raise ValueError('Adjacent lexical units cannot fit together in a window')
        end = min(token_count if last + 1 == len(unit_tokens) else min(unit_tokens[last + 1]),
                  start + capacity)
        windows.append((first, last, start, end))
        if last == len(unit_tokens) - 1:
            break
        next_first = last  # Share at least one whole unit, including for overlap=0.
        while next_first > first + 1 and end - min(unit_tokens[next_first - 1]) <= overlap:
            next_first -= 1
        first = next_first
    return windows


def wrap_content(tokenizer, content):
    # Generic PreTrainedTokenizerFast (ModernBERT) inherits a Python wrapper
    # method that adds *no* tokens, despite its Rust TemplateProcessing adding
    # CLS/SEP. Read the actual postprocessor rather than assuming that method.
    processor = tokenizer.backend_tokenizer.post_processor
    state = json.loads(processor.__getstate__()) if processor is not None else None
    if state and state['type'] == 'TemplateProcessing':
        prefix, suffix, seen = [], [], False
        for part in state['single']:
            if 'Sequence' in part:
                if seen or part['Sequence']['id'] != 'A':
                    raise ValueError('Unsupported single-sequence template')
                seen = True
            else:
                special = state['special_tokens'][part['SpecialToken']['id']]['ids']
                (suffix if seen else prefix).extend(special)
        if not seen:
            raise ValueError('Tokenizer template omitted input sequence')
    elif state and state['type'] in {'BertProcessing', 'RobertaProcessing'}:
        prefix, suffix = [state['cls'][1]], [state['sep'][1]]
    else:
        markers = tokenizer.build_inputs_with_special_tokens([-100000])
        if markers.count(-100000) != 1:
            raise ValueError('Unsupported tokenizer special-token layout')
        position = markers.index(-100000)
        prefix, suffix = markers[:position], markers[position+1:]
    if len(prefix)+len(suffix) != tokenizer.num_special_tokens_to_add(pair=False):
        raise ValueError('Special-token wrapper disagrees with tokenizer postprocessor')
    return prefix+content+suffix, list(range(len(prefix), len(prefix)+len(content)))


def build_windows(records, tokenizer, max_length=512, overlap=64, *, include_features=True):
    if not tokenizer.is_fast:
        raise ValueError('A fast tokenizer with character offsets is required')
    capacity = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    if capacity < 2 or not 0 <= overlap < capacity:
        raise ValueError('Invalid max_length/overlap')
    jobs = []
    for record_index, record in enumerate(progress(records, desc='Tokenize and align')):
        prompt = record['prompt']
        units = lexical_units(prompt)
        count = max(0, len(units)-1)
        if 'labels' in record and (len(record['labels']) != count or
                                  any(y not in (0, 1) for y in record['labels'])):
            raise ValueError(f"Invalid boundary labels: {record.get('id', record_index)}")
        if not count:
            continue
        ids, mapping = tokenize_units(tokenizer, prompt, units)
        windows = plan_windows(mapping, len(ids), capacity, overlap)
        best, candidates, layouts = {}, [], []
        for window_index, (first, last, start, end) in enumerate(windows):
            wrapped, positions = wrap_content(tokenizer, ids[start:end])
            candidates.append(Window(wrapped, record_index))
            layouts.append(positions)
            for gap in range(first, last):
                context = min(min(mapping[gap])-start, end-max(mapping[gap+1])-1)
                if gap not in best or context > best[gap][0]:
                    pair = tuple([positions[t-start] for t in mapping[u]] for u in (gap, gap+1))
                    best[gap] = (context, window_index, pair)
        if len(best) != count:
            raise ValueError('Overflow windows did not cover every legal boundary')
        for gap in range(count):
            _, index, pair = best[gap]
            window = candidates[index]
            window.gaps.append(gap)
            window.pairs.append(pair)
            if include_features:
                first, last, start, end = windows[index]
                positions = layouts[index]
                window.neighborhoods.append([
                    [positions[t-start] for t in mapping[u]]
                    for u in range(max(first, gap-1), min(last, gap+2)+1)])
                window.gap_features.append(gap_features(prompt[units[gap].end:units[gap+1].start]))
            if 'labels' in record:
                window.labels.append(record['labels'][gap])
        jobs.extend(window for window in candidates if window.gaps)
    return jobs
