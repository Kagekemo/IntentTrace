"""Bounded RAM and atomic, reconstructible NumPy embedding snapshots."""
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter
from uuid import uuid4
import zipfile

import numpy as np

from .uot_types import encoder_identity


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class PreparedChunks:
    texts: tuple[str, ...]
    embeddings: np.ndarray
    token_counts: np.ndarray | None

    def validate(self, require_counts=False):
        values = self.embeddings
        if (values.ndim != 2 or len(values) != len(self.texts) or values.dtype != np.float32
                or not np.isfinite(values).all()):
            raise ValueError("Invalid cached embedding shape, dtype or values")
        if self.texts and (not values.shape[1] or np.any(np.linalg.norm(values, axis=1) == 0)):
            raise ValueError("Invalid zero embedding")
        if self.token_counts is not None:
            if (self.token_counts.shape != (len(self.texts),) or self.token_counts.dtype.kind not in "iu"
                    or np.any(self.token_counts <= 0)):
                raise ValueError("Nonempty chunks require positive integer token counts")
        elif require_counts and self.texts:
            raise ValueError("token_count mass requires an encoder with count_tokens(texts)")
        return self


def prepare_chunks(embedder, texts, require_counts=False):
    texts = tuple(texts)
    counter = getattr(embedder, "count_tokens", None)
    raw_counts = counter(list(texts)) if callable(counter) else None
    if raw_counts is not None:
        raw_counts = np.asarray(raw_counts)
        if raw_counts.dtype.kind not in "iu":
            raise ValueError("Token counts must be integers")
    if require_counts and texts and raw_counts is None:
        raise ValueError("token_count mass requires an encoder with count_tokens(texts)")
    if raw_counts is not None and (raw_counts.shape != (len(texts),) or np.any(raw_counts <= 0)):
        raise ValueError("Nonempty chunks require positive integer token counts")
    values = (np.asarray(embedder.encode(list(texts)), dtype=np.float32) if texts else
              np.empty((0, getattr(embedder, "embedding_dim", 0)), dtype=np.float32))
    return PreparedChunks(texts, values, raw_counts).validate(require_counts)


class RequestEmbeddingCache:
    """Exact-text reuse within a request, optionally seeded by historical snapshots."""
    def __init__(self, embedder):
        self.embedder = embedder
        self.cache = {}
        self.counts = {}
        self.embedding_dim = getattr(embedder, "embedding_dim", 0)
        self.encode_calls = self.encoded_chunks = 0

    def metadata(self):
        return encoder_identity(self.embedder)

    def seed(self, prepared):
        self.cache.update(zip(prepared.texts, prepared.embeddings))
        if prepared.token_counts is not None:
            self.counts.update(zip(prepared.texts, prepared.token_counts.tolist()))

    def encode(self, texts):
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if missing:
            values = np.asarray(self.embedder.encode(missing), dtype=np.float32)
            if values.ndim != 2 or len(values) != len(missing) or not np.isfinite(values).all():
                raise ValueError("Embedding row count or values differ from input")
            self.encode_calls += 1
            self.encoded_chunks += len(missing)
            self.cache.update(zip(missing, values))
        return np.stack([self.cache[t] for t in texts]) if texts else np.empty((0, self.embedding_dim), np.float32)

    def count_tokens(self, texts):
        counter = getattr(self.embedder, "count_tokens", None)
        if not callable(counter):
            return None
        missing = list(dict.fromkeys(t for t in texts if t not in self.counts))
        if missing:
            self.counts.update(zip(missing, counter(missing)))
        return np.asarray([self.counts[t] for t in texts], dtype=np.int64)


class EmbeddingSnapshotCache:
    """One runtime-wide LRU; disk lifecycle is controlled by committed references."""
    def __init__(self, embedder, memory_mb=128):
        if not np.isfinite(memory_mb) or memory_mb < 0:
            raise ValueError("embedding cache memory budget must be finite and nonnegative")
        self.identity = encoder_identity(embedder)
        self.limit = int(memory_mb * 1024 * 1024)
        self.memory = OrderedDict()
        self.memory_bytes = 0
        self.reset_stats()

    def reset_stats(self):
        self.stats = dict(memory_hits=0, disk_hits=0, misses=0,
                          disk_read_seconds=0., disk_write_seconds=0.)

    def reference(self, texts):
        return digest(dict(version=1, encoder=self.identity, texts=list(texts))) + ".npz"

    def _remember(self, key, prepared):
        size = 256 + len(key.encode()) + prepared.embeddings.nbytes + (prepared.token_counts.nbytes if prepared.token_counts is not None else 0)
        size += sum(len(t.encode()) for t in prepared.texts)
        if key in self.memory:
            self.memory_bytes -= self.memory.pop(key)[1]
        if size <= self.limit:
            prepared.embeddings.setflags(write=False)
            if prepared.token_counts is not None:
                prepared.token_counts.setflags(write=False)
            while self.memory and self.memory_bytes + size > self.limit:
                _, (_, removed) = self.memory.popitem(last=False)
                self.memory_bytes -= removed
            self.memory[key] = (prepared, size)
            self.memory_bytes += size

    def load(self, directory, texts, reference=None, require_counts=False):
        directory = Path(directory)
        expected = self.reference(texts)
        if reference is not None and reference != expected:
            self.stats["misses"] += 1
            return None
        path = directory / expected
        key = str(path.resolve())
        if key in self.memory:
            prepared, _ = self.memory[key]
            self.memory.move_to_end(key)
            self.stats["memory_hits"] += 1
            return prepared.validate(require_counts)
        start = perf_counter()
        try:
            with np.load(path, allow_pickle=False) as payload:
                metadata = json.loads(str(payload["metadata"].item()))
                vectors = payload["embeddings"]
                counts = payload["token_counts"] if metadata["has_counts"] else None
                if (metadata["version"] != 1 or metadata["encoder"] != self.identity or metadata["texts"] != list(texts)
                        or metadata["array_sha256"] != hashlib.sha256(vectors.tobytes()).hexdigest()
                        or metadata["counts_sha256"] != (hashlib.sha256(counts.tobytes()).hexdigest() if counts is not None else None)):
                    raise ValueError("Embedding cache contents/identity mismatch")
                prepared = PreparedChunks(tuple(texts), vectors, counts).validate(require_counts)
        except (OSError, ValueError, KeyError, TypeError, IndexError, EOFError, zipfile.BadZipFile):
            self.stats["misses"] += 1
            return None
        finally:
            self.stats["disk_read_seconds"] += perf_counter() - start
        self.stats["disk_hits"] += 1
        self._remember(key, prepared)
        return prepared

    def save(self, directory, prepared):
        prepared.validate()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        reference = self.reference(prepared.texts)
        path = directory / reference
        if path.exists():
            existing = self.load(directory, prepared.texts, reference,
                                 require_counts=prepared.token_counts is not None)
            if existing is not None:
                return reference
        metadata = dict(version=1, encoder=self.identity, texts=list(prepared.texts),
                        has_counts=prepared.token_counts is not None,
                        array_sha256=hashlib.sha256(prepared.embeddings.tobytes()).hexdigest(),
                        counts_sha256=hashlib.sha256(prepared.token_counts.tobytes()).hexdigest()
                        if prepared.token_counts is not None else None)
        start = perf_counter()
        temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
        try:
            with temporary.open("wb") as handle:
                np.savez(handle, embeddings=prepared.embeddings,
                         token_counts=prepared.token_counts if prepared.token_counts is not None else np.array([], dtype=np.int64),
                         metadata=np.array(json.dumps(metadata, ensure_ascii=False, sort_keys=True)))
            temporary.replace(path)
        finally:
            if temporary.exists():
                temporary.unlink()
            self.stats["disk_write_seconds"] += perf_counter() - start
        self._remember(str(path.resolve()), prepared)
        return reference

    def cleanup(self, directory, references):
        directory = Path(directory)
        keep = set(references)
        for path in directory.glob("*"):
            if re.fullmatch(r"[0-9a-f]{64}\.npz(?:\.[0-9a-f]{32}\.tmp)?", path.name) and path.name not in keep:
                path.unlink(missing_ok=True)
                key = str(path.resolve())
                if key in self.memory:
                    self.memory_bytes -= self.memory.pop(key)[1]
