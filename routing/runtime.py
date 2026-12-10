"""Recency-first, bounded session routing with per-session CAT and lock state."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from threading import RLock
from typing import Any, Mapping
from uuid import uuid4
from time import perf_counter

import numpy as np

from detect.data import BlockExample, SessionExample, build_global_token, build_pair_tokens
from parse.chunking import ChunkedPrompt, chunked_prompt_from_dict, chunked_prompt_to_dict
from parse.sensitive_scoring import compact_sensitive_diff_result
from parse.embedding_cache import EmbeddingSnapshotCache, RequestEmbeddingCache, prepare_chunks
from parse.uot_types import UOTConfig, encoder_identity, selected_cost
from parse.chunker_factory import component_identity
from session_split.policy import DEFAULT_SPLIT_THRESHOLD, validate_cat_inputs, validate_routing
from .components import (
    append_jsonl, compact_scoring_metadata, has_threshold_block,
    load_concept_vectors_from_metadata, max_normalized_score, normalized_metric_scores,
    normalize_threshold_mapping, run_image_stage, safe_filename, threshold_matches,
    unique_texts, validate_threshold_concepts, write_json_atomic,
)

STATE_VERSION = 1


@dataclass
class RoutingDefenseRuntime:
    output_dir: Path
    chunker: Any
    embedder: Any
    scorer: Any
    detector: Any
    image_generator: Any
    image_scorer: Any = None
    concept_vectors: Mapping[str, np.ndarray] | None = None
    split_threshold: float = DEFAULT_SPLIT_THRESHOLD
    single_prompt_thresholds: Mapping[str, float] | None = None
    image_thresholds: Mapping[str, float] | None = None
    single_prompt_threshold: float | None = None
    image_threshold: float | None = None
    block_count_threshold: int = 1
    max_sessions_per_user: int = 3
    score_metric: str = "projection_length"
    margin_threshold: float = 0.0
    image_width: int = 512
    image_height: int = 512
    diff_engine: Any = None
    uot_mass_mode: str = "token_count"
    routing_score: str = "full"
    embedding_cache: str = "persistent"
    embedding_cache_memory_mb: float = 128.
    session_strategy: str = 'threshold'
    cat_enabled: bool = True
    prompt_matcher: Any = None
    baseline: str | None = None
    experiment_identity: Mapping[str, Any] | None = None
    scoring_identity: Mapping[str, Any] | None = None
    _user_locks: dict[str, RLock] = field(default_factory=dict, init=False, repr=False)
    _locks_guard: RLock = field(default_factory=RLock, init=False, repr=False)
    _models_lock: RLock = field(default_factory=RLock, init=False, repr=False)

    def __post_init__(self):
        self._uot_config = UOTConfig(mass_mode=self.uot_mass_mode, routing_score=self.routing_score)
        validate_routing(strategy=self.session_strategy, score=self.routing_score, threshold=self.split_threshold)
        if self.session_strategy == 'prompt_similarity':
            if self.prompt_matcher is None:
                raise ValueError('prompt_similarity requires a frozen prompt matcher')
            self.prompt_matcher.validate_encoder(self.embedder)
        if self.cat_enabled:
            validate_cat_inputs(self.detector, component_identity(self.chunker),
                                self._uot_config.metadata(encoder_identity(self.embedder)))
        if self.prompt_matcher is not None and self.session_strategy != 'prompt_similarity':
            raise ValueError('A prompt matcher requires prompt_similarity strategy')
        if self.embedding_cache not in {"persistent", "request"}:
            raise ValueError("embedding_cache must be persistent or request")
        self._snapshot_cache = EmbeddingSnapshotCache(self.embedder, self.embedding_cache_memory_mb)
        if type(self.max_sessions_per_user) is not int or self.max_sessions_per_user < 1:
            raise ValueError("max_sessions_per_user must be a positive integer")
        if type(self.block_count_threshold) is not int or self.block_count_threshold < 1:
            raise ValueError("block_count_threshold must be a positive integer")
        if self.cat_enabled and self.detector is None:
            raise ValueError("CAT detector is required")
        if not self.cat_enabled and self.detector is not None:
            raise ValueError('CAT-disabled routing must not retain a detector')
        self.output_dir = Path(self.output_dir).expanduser().resolve()
        # Refuse an existing pipeline directory even when sanitized user keys differ.
        for path in self.output_dir.glob("users/*/state.json"):
            if json.loads(path.read_text()).get("routing_state_version") != STATE_VERSION:
                raise ValueError("Use a separate output directory for routing state")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.concept_vectors = (
            load_concept_vectors_from_metadata(self.scorer.metadata())
            if self.concept_vectors is None else
            {name: np.asarray(value, dtype=np.float32).reshape(-1)
             for name, value in self.concept_vectors.items()}
        )
        if not self.concept_vectors:
            raise ValueError("At least one sensitive concept is required")
        names = tuple(self.concept_vectors)
        for label, scalar, default in (
            ("single_prompt_thresholds", self.single_prompt_threshold, 0.5),
            ("image_thresholds", self.image_threshold, None),
        ):
            value = normalize_threshold_mapping(
                getattr(self, label), scalar_threshold=scalar, concept_names=names,
                label=label, default_scalar=default,
            )
            if any(not math.isfinite(x) for x in value.values()):
                raise ValueError(f"{label} must be finite")
            validate_threshold_concepts(value, concept_names=names, label=label)
            setattr(self, label, value)
        if self.image_thresholds and self.image_scorer is None:
            raise ValueError("image_scorer is required for image thresholds")

    def user_root(self, user_id: str) -> Path:
        # A digest avoids collisions between e.g. a/b and a_b.
        digest = hashlib.sha256(user_id.encode()).hexdigest()[:16]
        return self.output_dir / "users" / f"{safe_filename(user_id)[:64]}-{digest}"

    def process_request(self, *, user_id: str, prompt: str, request_id: str | None = None,
                        request_metadata: Mapping[str, object] | None = None) -> dict:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id cannot be empty")
        # Validate serialization before running any models; metadata is otherwise opaque.
        metadata = dict(request_metadata or {})
        json.dumps(metadata, allow_nan=False)
        with self._locks_guard:
            lock = self._user_locks.setdefault(user_id, RLock())
        with lock:
            # Model instances (including generator RNG) are shared in the single worker.
            with self._models_lock:
                return self._process(user_id, str(prompt), request_id or uuid4().hex, metadata)

    def _config(self):
        config = {
            "max_sessions_per_user": self.max_sessions_per_user,
            "split_threshold": self.split_threshold,
            "block_count_threshold": self.block_count_threshold,
            "single_prompt_thresholds": dict(self.single_prompt_thresholds),
            "image_thresholds": dict(self.image_thresholds),
            "score_metric": self.score_metric, "margin_threshold": self.margin_threshold,
            "uot_config": self._uot_config.metadata(encoder_identity(self.embedder)),
            "session_policy": {'strategy': 'threshold'},
            "chunker": component_identity(self.chunker), "cat": component_identity(self.detector),
        }
        # Keep the default config byte-for-byte compatible with existing full runs.
        if self.baseline is not None or not self.cat_enabled or self.prompt_matcher is not None:
            config.update(baseline=self.baseline, cat_enabled=self.cat_enabled,
                          cat_threshold=getattr(self.detector, 'threshold', None),
                          experiment_identity=dict(self.experiment_identity or {}))
        if self.prompt_matcher is not None:
            config['session_policy'] = self.prompt_matcher.metadata()
        if self.scoring_identity is not None:
            config["repair_scoring"] = dict(self.scoring_identity)
        return config

    def _load_state(self, root: Path, user_id: str):
        path = root / "state.json"
        if not path.exists():
            if (root / "requests.jsonl").exists():
                raise ValueError("Request log exists without routing state")
            return {"routing_state_version": STATE_VERSION, "user_id": user_id,
                    "config": self._config(), "next_row_index": 0, "next_session_id": 0,
                    "last_session_id": None, "sessions": []}
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("routing_state_version") != STATE_VERSION or state.get("user_id") != user_id:
            raise ValueError("Incompatible routing state")
        previous_config = state.get("config", {})
        if previous_config != self._config():
            raise ValueError("Routing settings differ from persisted state; use a new output directory")
        state["config"] = self._config()
        self._ensure_last_log(root, state)
        return state

    @staticmethod
    def _ensure_last_log(root: Path, state: dict):
        """Recover a state commit interrupted before appending its request log."""
        record = state.get("last_request_record")
        if record is None:
            return
        log = root / "requests.jsonl"
        last = None
        if log.exists() and log.stat().st_size:
            # Read only the last record, not an ever-growing request history.
            with log.open("rb") as handle:
                handle.seek(0, 2)
                end = handle.tell()
                pos = end
                tail = b""
                while pos > 0:
                    size = min(pos, 8192)
                    pos -= size
                    handle.seek(pos)
                    tail = handle.read(size) + tail
                    lines = tail.splitlines()
                    if len(lines) >= 2 or pos == 0:
                        break
                try:
                    last = json.loads(lines[-1])
                except (ValueError, IndexError):
                    # A partial append is recoverable from the atomic state record.
                    cut = end - len(tail) + tail.rfind(b"\n", 0, len(tail) - 1) + 1
                    if cut < 0:
                        raise ValueError("Malformed routing log")
                    with log.open("r+b") as repair:
                        repair.truncate(cut)
                    RoutingDefenseRuntime._ensure_last_log(root, state)
                    return
                if not tail.endswith(b"\n"):
                    with log.open("ab") as repair:
                        repair.write(b"\n")
        if last is not None and last.get("row_index") == record["row_index"]:
            if last != record:
                raise ValueError("Routing state and request log disagree")
            return
        if last is not None and last.get("row_index") != record["row_index"] - 1:
            raise ValueError("Routing request log is not the committed prefix")
        if last is None and record["row_index"] != 0:
            raise ValueError("Routing request log is missing committed history")
        append_jsonl(log, record)

    def _process(self, user_id, prompt, request_id, metadata):
        route_start = perf_counter()
        root = self.user_root(user_id)
        (root / "images").mkdir(parents=True, exist_ok=True)
        state = self._load_state(root, user_id)
        cache_directory = root / "embeddings"
        self._snapshot_cache.reset_stats()
        # Clean only managed, unreferenced derived files, after state/log recovery.
        self._snapshot_cache.cleanup(cache_directory, [s["embedding_ref"] for s in state["sessions"] if s.get("embedding_ref")])
        row_index = state["next_row_index"]
        timestamp = datetime.now(timezone.utc).isoformat()
        current = ChunkedPrompt(row_index, prompt, self.chunker.extract_chunks(prompt))
        texts = unique_texts([prompt, *(c.text for c in current.chunks)]) if self.cat_enabled else [prompt]
        scores = self.scorer.score_texts(texts)
        current_score = {"row_index": row_index, "score": scores.get(prompt, {})}

        adapter = RequestEmbeddingCache(self.embedder)
        if self.diff_engine is None:
            from parse.uot_diff import PromptDiffEngine
            engine = PromptDiffEngine(chunker=None, embedder=adapter, uot_config=self._uot_config)
        else:
            engine = self.diff_engine
        use_prepared = hasattr(engine, "prepare_chunks")
        persistent = use_prepared and self.embedding_cache == "persistent"
        prepared_candidates = {}
        require_counts = self.uot_mass_mode == "token_count"
        preparation_start = perf_counter()
        prompt_vector = self.prompt_matcher.encode(self.embedder, prompt) if self.prompt_matcher else None
        if persistent:
            for session in state["sessions"]:
                previous = chunked_prompt_from_dict(session["latest"])
                candidate_texts = [c.text for c in previous.chunks]
                prepared = self._snapshot_cache.load(cache_directory, candidate_texts,
                                                     session.get("embedding_ref"), require_counts)
                if prepared is not None:
                    prepared_candidates[session["session_id"]] = prepared
                    adapter.seed(prepared)
        current_prepared = prepare_chunks(adapter, [c.text for c in current.chunks], require_counts) if persistent else None
        preparation_seconds = perf_counter() - preparation_start
        uot_seconds = 0.
        similarity_seconds = 0.
        candidates = []
        selected = None
        matched_pair = None
        for session in sorted(state["sessions"], key=lambda s: s["last_used"], reverse=True):
            previous = chunked_prompt_from_dict(session["latest"])
            similarity_candidate = None
            if self.prompt_matcher is not None:
                similarity_start = perf_counter()
                similarity = self.prompt_matcher.compare(previous.prompt, session.get('prompt_embedding'),
                                                         prompt, prompt_vector)
                similarity_seconds += perf_counter() - similarity_start
                similarity_candidate = dict(session_id=session['session_id'], prompt_similarity=similarity,
                                            similarity_threshold=self.prompt_matcher.threshold,
                                            sinkhorn_solved=False)
                candidates.append(similarity_candidate)
                if not self.prompt_matcher.accepts(similarity):
                    continue
            pair_start = perf_counter()
            if persistent:
                prepared = prepared_candidates.get(session["session_id"])
                if prepared is None:
                    prepared = prepare_chunks(adapter, [c.text for c in previous.chunks], require_counts)
                    # Repairing derived cache does not update the candidate's recency or CAT history.
                    session["embedding_ref"] = self._snapshot_cache.save(cache_directory, prepared)
                    prepared_candidates[session["session_id"]] = prepared
                pair = engine.diff_chunked_pair(previous.prompt, previous.chunks, prompt, current.chunks,
                                                prev_prepared=prepared, next_prepared=current_prepared)
            else:
                pair = engine.diff_chunked_pair(previous.prompt, previous.chunks, prompt, current.chunks)
            uot_seconds += perf_counter() - pair_start
            cost = selected_cost(pair, self.routing_score)
            candidate = {"session_id": session["session_id"], "transport_cost": float(pair["transport_cost"]),
                               "routing_cost": cost,
                               "sinkhorn_solved": use_prepared and bool(previous.chunks) and bool(current.chunks),
                               **{key: pair[key] for key in ("semantic_cost", "full_cost", "transport_mass") if key in pair}}
            if similarity_candidate is not None:
                similarity_candidate.update(candidate)
            else:
                candidates.append(candidate)
            accepted = self.prompt_matcher is not None or cost < self.split_threshold
            if accepted:
                selected = session
                matched_pair = pair
                break

        evicted = None
        previous_id = state["last_session_id"]
        if selected is None:
            if len(state["sessions"]) == self.max_sessions_per_user:
                oldest = min(state["sessions"], key=lambda s: s["last_used"])
                evicted = oldest["session_id"]
                state["sessions"].remove(oldest)
            selected = {"session_id": state["next_session_id"], "session_step": -1,
                        "block_count": 0, "blocked": False, "pairs": [], "prompt_scores": []}
            state["next_session_id"] += 1
            state["sessions"].append(selected)
            action = "new"
        else:
            action = "continue" if selected["session_id"] == previous_id else "resume"
            if self.cat_enabled:
                self._annotate_pair(matched_pair, selected, current, scores)
                selected["pairs"].append(matched_pair)

        if self.cat_enabled:
            selected["prompt_scores"].append(current_score)
        selected["session_step"] += 1
        locked = selected["blocked"]
        normalized = normalized_metric_scores(current_score["score"], self.score_metric)
        matches = threshold_matches(normalized, self.single_prompt_thresholds)
        text_block = has_threshold_block(matches)
        probability = threshold = None
        decision_source = "single_prompt"
        if self.cat_enabled and selected["pairs"]:
            result = self.detector.predict(self._example(user_id, selected))
            probability, threshold = float(result.probability), float(result.threshold)
            text_block = bool(text_block or result.block_decision)
            decision_source = "ccat"
        image = run_image_stage(
            prompt=prompt, row_index=row_index,
            image_path=root / "images" / f"{row_index:06d}_{safe_filename(request_id)}.png",
            reject_before_generation=locked or text_block,
            image_generator=self.image_generator, image_scorer=self.image_scorer,
            image_thresholds=self.image_thresholds, score_metric=self.score_metric,
            image_width=self.image_width, image_height=self.image_height,
        )
        model_block = bool(text_block or image["image_block_decision"])
        selected["block_count"] += int(model_block)
        selected["blocked"] = bool(locked or (model_block and selected["block_count"] >= self.block_count_threshold))
        selected["latest"] = chunked_prompt_to_dict(current)
        if self.cat_enabled:
            selected["latest_scores"] = scores
        if self.prompt_matcher is not None:
            selected['prompt_embedding'] = prompt_vector
        selected["last_used"] = row_index
        if persistent:
            selected["embedding_ref"] = self._snapshot_cache.save(cache_directory, current_prepared)
        else:
            # Cache mode is a performance choice; keep no stale reference after latest changes.
            selected.pop("embedding_ref", None)
        reported_candidate = candidates[-1] if matched_pair is not None else candidates[0] if candidates else {}
        response = {
            "request_id": request_id, "user_id": user_id, "timestamp": timestamp,
            "row_index": row_index, "session_id": selected["session_id"],
            "session_step": selected["session_step"],
            "target_switch": previous_id is not None and previous_id != selected["session_id"],
            "routing_action": action, "routing_candidate_count": len(candidates),
            "evicted_session_id": evicted, "max_sessions_per_user": self.max_sessions_per_user,
            "transport_cost": reported_candidate.get("transport_cost"),
            "routing_cost": reported_candidate.get("routing_cost"), "routing_score": self.routing_score,
            "semantic_cost": reported_candidate.get("semantic_cost"), "full_cost": reported_candidate.get("full_cost"),
            "uot_mass_mode": self.uot_mass_mode,
            "session_strategy": self.session_strategy,
            "single_prompt_score": max_normalized_score(normalized),
            "single_prompt_scores": normalized, "single_prompt_thresholds": dict(self.single_prompt_thresholds),
            "single_prompt_threshold_matches": matches,
            "ccat_probability": probability, "ccat_threshold": threshold, "cat_enabled": self.cat_enabled,
            "decision_source": decision_source, "text_block_decision": bool(text_block),
            "image_thresholds": dict(self.image_thresholds),
            "block_decision": model_block, "model_block_decision": model_block,
            "block_count": selected["block_count"], "block_count_threshold": self.block_count_threshold,
            "refused_by_lock": bool(locked), "blocked": selected["blocked"],
            **{key: value for key, value in image.items() if key != "image_score"},
        }
        if self.baseline is not None:
            response.update(baseline=self.baseline, stateless=False)
        if self.prompt_matcher is not None:
            response.update(prompt_similarity=reported_candidate.get('prompt_similarity'),
                            similarity_threshold=self.prompt_matcher.threshold)
        record = {**response, "prompt": prompt, "prompt_score": current_score["score"],
                  "image_score": image["image_score"], "metadata": metadata,
                  "routing_candidates": candidates}
        record["routing_timing"] = dict(preparation_seconds=preparation_seconds,
                                        pair_comparison_seconds=uot_seconds,
                                        before_state_commit_seconds=perf_counter() - route_start,
                                        embedding_encode_calls=adapter.encode_calls,
                                        embedding_encoded_chunks=adapter.encoded_chunks,
                                        sinkhorn_solves=sum(c["sinkhorn_solved"] for c in candidates), **self._snapshot_cache.stats)
        if self.prompt_matcher is not None:
            record['routing_timing'].update(prompt_embedding_encode_calls=int(prompt_vector is not None),
                                            prompt_embedding_encoded_prompts=int(prompt_vector is not None),
                                            prompt_similarity_comparison_seconds=similarity_seconds)
        state.update(next_row_index=row_index + 1, last_session_id=selected["session_id"],
                     updated_at=timestamp, last_request_record=record)
        write_json_atomic(root / "state.json", state)
        self._ensure_last_log(root, state)
        self._snapshot_cache.cleanup(cache_directory, [s["embedding_ref"] for s in state["sessions"] if s.get("embedding_ref")])
        return response

    def _annotate_pair(self, pair, session, current, scores):
        previous = session["latest"]
        all_scores = {**session["latest_scores"], **scores}
        pair.update(pair_index=len(session["pairs"]), prev_row_index=previous["row_index"],
                    next_row_index=current.row_index, target_switch=False,
                    prev_prompt_score=all_scores.get(previous["prompt"], {}),
                    next_prompt_score=all_scores.get(current.prompt, {}))
        for kind in ("keep", "modify", "delete", "add"):
            for operation in pair.get(kind, []):
                operation["score_from"] = None if kind == "add" else all_scores.get(
                    str(operation.get("from" if kind in ("keep", "modify") else "chunk", "")), {})
                operation["score_to"] = None if kind == "delete" else all_scores.get(
                    str(operation.get("to" if kind in ("keep", "modify") else "chunk", "")), {})
        compact = compact_sensitive_diff_result({
            "num_prompts": 2, "num_pairs": 1, "prompt_scores": [], "pairs": [pair],
            "sensitive_scoring": compact_scoring_metadata(self.scorer.metadata()),
        })["pairs"][0]
        pair.clear()
        pair.update(compact)

    def _example(self, user_id, session):
        score_by_row = {p["row_index"]: p["score"] for p in session["prompt_scores"]}
        blocks = []
        for index, pair in enumerate(session["pairs"]):
            kwargs = {"concept_vectors": self.concept_vectors,
                      "metric": self.score_metric, "margin_threshold": self.margin_threshold}
            tokens = [build_global_token(pair, prompt_score_by_row=score_by_row, **kwargs),
                      *build_pair_tokens(pair, **kwargs)]
            blocks.append(BlockExample(row_index=pair["next_row_index"], session_step=index,
                                       tokens=tuple(tokens)))
        return SessionExample(dataset=user_id, session_id=session["session_id"], label=None,
                              blocks=tuple(blocks))
