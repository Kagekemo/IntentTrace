"""Teacher ingestion, audit and deterministic group-safe train/validation split."""

from __future__ import annotations

from collections import Counter, defaultdict
import copy
import csv
import hashlib
import json
from pathlib import Path
import random

from project import project_path

from .boundaries import PREPROCESS_VERSION, align_teacher
from .progress import progress


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def records_fingerprint(records) -> str:
    """Portable label/content/split identity, independent of absolute source paths."""
    keys = ('id', 'dataset', 'row_index', 'session_id', 'prompt', 'labels',
            'teacher_spans', 'group_id', 'split')
    return fingerprint([{k: r.get(k) for k in keys} for r in sorted(records, key=lambda r: r['id'])])


def audit_identity(prepared, reference_config=None, reference_prepared=None):
    """Do not certify old remote labels from matching IDs/counts alone."""
    result = {'prepared_fingerprint': prepared['fingerprint'],
              'records_fingerprint': records_fingerprint(prepared['records']),
              'status': 'current_data_only', 'labels_verified': False}
    if reference_prepared is not None:
        same = result['records_fingerprint'] == records_fingerprint(reference_prepared['records'])
        result.update(status='verified_equal' if same else 'content_mismatch', labels_verified=same)
    elif reference_config is not None:
        portable = reference_config.get('records_fingerprint')
        same = (portable == result['records_fingerprint'] if portable else
                reference_config.get('data_fingerprint') == prepared['fingerprint'])
        relocated = False
        # Older fingerprints include absolute paths. Reconstruct the expected
        # full hash using only source path relocation; never infer label identity
        # from matching counts or IDs. A hash match proves all other fields agree.
        cache_dir = reference_config.get('cache_dir', '')
        suffix = '/parse/chunking_sequence_model/outputs/hf_cache'
        if not same and cache_dir.endswith(suffix):
            root = cache_dir[:-len(suffix)]
            candidate = copy.deepcopy({k: v for k, v in prepared.items() if k != 'fingerprint'})
            mappings = []
            for source in candidate.get('sources', []):
                for key in ('teacher', 'pair_csv'):
                    original = source.get(key)
                    if original and '/dataset/' in original:
                        source[key] = root+'/dataset/'+original.rsplit('/dataset/', 1)[1]
                        mappings.append({'field': key, 'from': original, 'to': source[key]})
            relocated = bool(mappings) and fingerprint(candidate) == reference_config.get('data_fingerprint')
            if not relocated and candidate.get('records_fingerprint') == result['records_fingerprint']:
                # New prepare artifacts add this redundant, verified digest.
                # Removing only that derived field can reconstruct an old hash.
                candidate.pop('records_fingerprint')
                relocated = bool(mappings) and fingerprint(candidate) == reference_config.get('data_fingerprint')
                if relocated:
                    result['ignored_derived_fields'] = ['records_fingerprint']
            if relocated:
                same = True
                result['verified_path_relocations'] = mappings
        ids_match = all(set(reference_config.get(split+'_ids', [])) ==
                        {r['id'] for r in prepared['records'] if r.get('split') == split}
                        for split in ('train', 'validation'))
        counts = Counter(y for r in prepared['records'] if r.get('split') == 'train' for y in r['labels'])
        saved = reference_config.get('class_counts', {})
        result.update(reference_data_fingerprint=reference_config.get('data_fingerprint'),
                      selected_ids_match=ids_match,
                      class_counts_match=(counts[0] == saved.get('negative') and counts[1] == saved.get('positive')),
                      labels_verified=same,
                      status=('verified_path_relocation' if relocated else 'verified_equal')
                             if same else 'unverified_remote_content')
    return result


def write_json(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def resolve_spec_path(value: str) -> Path:
    return project_path(value)

def teacher_sources(specs: str | None, teacher_jsons: list[str] | None) -> list[dict]:
    sources = []
    if specs:
        path = Path(specs).expanduser().resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload["datasets"] if isinstance(payload, dict) else payload
        for row in rows:
            if not row.get('chunk_json') and not row.get('chunk_csv'):
                raise ValueError('Each dataset requires chunk_json or chunk_csv')
            pair_csv = resolve_spec_path(row["chunk_csv"]) if row.get("chunk_csv") else None
            teacher = resolve_spec_path(row["chunk_json"]) if row.get("chunk_json") else pair_csv.with_suffix(".json")
            sources.append({"dataset": row["dataset"], "teacher": teacher, "pair_csv": pair_csv})
    for filename in teacher_jsons or []:
        path = Path(filename).expanduser().resolve()
        pair = path.with_suffix(".csv")
        sources.append({"dataset": path.stem, "teacher": path, "pair_csv": pair if pair.exists() else None})
    if not sources:
        raise ValueError("Supply --dataset-specs or --teacher-json")
    names = [s["dataset"] for s in sources]
    if len(names) != len(set(names)):
        raise ValueError("Dataset names must be unique")
    return sources


def session_map(pair_csv: Path | None, indices: list[int]) -> dict[int, int]:
    if not indices:
        return {}
    if pair_csv is None:
        return {i: i for i in indices}
    with pair_csv.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"pair_index", "prev_row_index", "next_row_index", "target_switch"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"{pair_csv} must be a session-pair CSV with {sorted(required)}")
        pairs = sorted(list(reader), key=lambda r: int(r["pair_index"]))
    sessions = {min(indices): 0}
    current = 0
    for row in pairs:
        previous, following = int(row["prev_row_index"]), int(row["next_row_index"])
        if previous not in sessions or sessions[previous] != current or following in sessions:
            raise ValueError(f"{pair_csv}: invalid or disconnected session-pair sequence")
        switch = row["target_switch"].strip().lower()
        if switch not in {"true", "false", "0", "1"}:
            raise ValueError(f"{pair_csv}: invalid target_switch {switch!r}")
        current += switch in {"true", "1"}
        sessions[following] = current
    if any(i not in sessions for i in indices):
        raise ValueError(f"{pair_csv}: row_index not reachable from pairs")
    return sessions


def read_teachers(sources: list[dict], *, progress_position=0) -> tuple[list[dict], dict]:
    valid = []
    rejected = []
    counts = {}
    for source in sources:
        dataset = source["dataset"]
        payload = json.loads(source["teacher"].read_text(encoding="utf-8"))
        if payload.get("version") != 1:
            raise ValueError(f"{source['teacher']}: unsupported chunk cache version")
        items = payload["items"]
        indices = [int(item["row_index"]) for item in items]
        if len(indices) != len(set(indices)):
            raise ValueError(f"{dataset}: duplicate row_index")
        sessions = session_map(source["pair_csv"], indices)
        stats = Counter(total=len(items), valid=0, rejected=0, repaired_chunks=0)
        with progress(items, desc=f"Align Teacher {dataset}", position=progress_position,
                      leave=progress_position == 0) as bar:
            for item in bar:
                try:
                    labels, spans, repairs = align_teacher(item)
                except (ValueError, KeyError, TypeError) as error:
                    reason = str(error)
                    stats["rejected"] += 1
                    stats[reason] += 1
                    rejected.append({"dataset": dataset, "row_index": item.get("row_index"), "reason": reason})
                    continue
                row_index = int(item["row_index"])
                valid.append({
                    "id": f"{dataset}:{row_index}", "dataset": dataset,
                    "row_index": row_index, "session_id": sessions[row_index],
                    "prompt": item["prompt"], "labels": labels,
                    "teacher_spans": spans,
                })
                stats["valid"] += 1
                stats["repaired_chunks"] += repairs
        counts[dataset] = {**dict(stats), 'teacher_metadata': payload.get('metadata', {})}
    return valid, {"datasets": counts, "rejected": rejected}


def assign_splits(records: list[dict], fraction: float = 0.1, seed: int = 42) -> dict:
    if not 0 < fraction < 1:
        raise ValueError("validation fraction must be between 0 and 1")
    parent = {}

    def find(key):
        parent.setdefault(key, key)
        root = key
        while parent[root] != root:
            root = parent[root]
        while parent[key] != key:
            following = parent[key]
            parent[key] = root
            key = following
        return root

    duplicate = {}
    labels = defaultdict(set)
    with progress(records, desc="Group sessions and duplicate prompts") as bar:
        for row in bar:
            session = (row["dataset"], row["session_id"])
            root = find(session)
            normalized = " ".join(row["prompt"].split()).casefold()
            labels[normalized].add(tuple(row["labels"]))
            if normalized in duplicate:
                other = find(duplicate[normalized])
                if root != other:
                    parent[root] = other
            else:
                duplicate[normalized] = session
    groups = defaultdict(list)
    for row in records:
        groups[find((row["dataset"], row["session_id"]))].append(row)
    if len(groups) < 2:
        raise ValueError("Need at least two independent groups for train/validation isolation")
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    target = max(1, round(len(records) * fraction))
    selected = set()
    total = 0
    # A prefix of shuffled whole groups is reproducible and cannot leak sessions.
    for key in keys[:-1]:
        if total >= target:
            break
        selected.add(key)
        total += len(groups[key])
    for key, rows in groups.items():
        group_id = fingerprint(key)[:16]
        for row in rows:
            row["group_id"] = group_id
            row["split"] = "validation" if key in selected else "train"
    return {
        "seed": seed, "requested_validation_fraction": fraction,
        "actual_validation_fraction": total / len(records), "independent_groups": len(groups),
        "duplicate_occurrences": len(records) - len(duplicate),
        "conflicting_duplicate_texts": sum(len(v) > 1 for v in labels.values()),
        "counts": dict(Counter(f"{r['dataset']}/{r['split']}" for r in records)),
    }


def prepare(specs, teacher_jsons, output_dir, fraction=0.1, seed=42, overwrite=False):
    output = Path(output_dir)
    targets = [output / name for name in ("prepared.json", "audit.json")]
    if not overwrite and any(path.exists() for path in targets):
        raise FileExistsError(f"Prepared output exists in {output}; use --overwrite")
    sources = teacher_sources(specs, teacher_jsons)
    records, audit = read_teachers(sources)
    split = assign_splits(records, fraction, seed)
    provenance = []
    for source in sources:
        identity = {k: str(v) if v is not None else None for k, v in source.items()}
        identity['teacher_sha256'] = hashlib.sha256(source['teacher'].read_bytes()).hexdigest()
        identity['pair_csv_sha256'] = (hashlib.sha256(source['pair_csv'].read_bytes()).hexdigest()
                                       if source['pair_csv'] is not None else None)
        identity['teacher_metadata'] = audit['datasets'][source['dataset']]['teacher_metadata']
        provenance.append(identity)
    payload = {"version": 1, "preprocess_version": PREPROCESS_VERSION,
               "sources": provenance,
               "split": split, "records": records}
    payload['records_fingerprint'] = records_fingerprint(records)
    payload["fingerprint"] = fingerprint(payload)
    write_json(targets[0], payload)
    write_json(targets[1], audit)
    return {"prepared": str(targets[0]), "audit": str(targets[1]), **split}


def load_prepared(path: str | Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("version") != 1 or payload.get("preprocess_version") != PREPROCESS_VERSION:
        raise ValueError("Unsupported prepared data/preprocessing version")
    expected = payload["fingerprint"]
    if fingerprint({k: v for k, v in payload.items() if k != "fingerprint"}) != expected:
        raise ValueError("Prepared data fingerprint mismatch")
    if 'records_fingerprint' in payload and payload['records_fingerprint'] != records_fingerprint(payload['records']):
        raise ValueError('Prepared portable records fingerprint mismatch')
    return payload
