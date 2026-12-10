"""Consecutive prompt semantic diff via Unbalanced Optimal Transport."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Protocol

import numpy as np
import ot

from parse.chunking import Chunk, ChunkedPrompt
from parse.embedding_cache import PreparedChunks, prepare_chunks
from parse.uot_types import UOTConfig, encoder_identity
from parse.progress import progress


class ChunkerProtocol(Protocol):
    def extract_chunks(self, prompt: str) -> List[Chunk]:
        ...


class EmbedderProtocol(Protocol):
    def encode(self, texts: List[str]) -> np.ndarray:
        ...


@dataclass(frozen=True)
class ThresholdConfig:
    keep_distance: float = 0.10
    modify_low: float = 0.10
    modify_high: float = 0.45
    flow_ratio: float = 0.50
    weak_flow_ratio: float = 0.20


@dataclass(frozen=True)
class ChangepointConfig:
    alpha: float = 0.3
    beta: float = 0.3
    k: float = 2.0
    min_delete_count: int = 1
    min_add_count: int = 1


TRANSPORT_STATS_COLUMNS = [
    "pair_index",
    "prev_row_index",
    "next_row_index",
    "num_prev_chunks",
    "num_next_chunks",
    "transport_cost",
    "semantic_cost", "full_cost", "routing_cost", "routing_score", "uot_mass_mode",
    "mean_prev",
    "variance_prev",
    "std_prev",
    "upper_bound",
    "mean",
    "variance",
    "std",
    "delete_count",
    "add_count",
    "delete_ratio_prev",
    "add_ratio_next",
    "cost_spike",
    "action_spike",
    "changepoint",
    "prev_user_name",
    "next_user_name",
    "target_switch",
]


class PromptDiffEngine:
    def __init__(
        self,
        chunker: ChunkerProtocol | None,
        embedder: EmbedderProtocol,
        threshold_mode: str = "default",
        threshold_config: ThresholdConfig = ThresholdConfig(),
        uot_config: UOTConfig = UOTConfig(),
    ) -> None:
        self.chunker = chunker
        self.embedder = embedder
        self.threshold_mode = threshold_mode
        self.threshold_config = threshold_config
        self.uot_config = uot_config

    def metadata(self):
        return self.uot_config.metadata(encoder_identity(self.embedder))

    def prepare_chunks(self, chunks):
        return prepare_chunks(self.embedder, [c.text for c in chunks], self.uot_config.mass_mode == "token_count")

    def _weights(self, prepared):
        if not prepared.texts:
            return np.empty(0, dtype=np.float64)
        if self.uot_config.mass_mode == "uniform":
            return self._uniform_weights(len(prepared.texts))
        prepared.validate(require_counts=True)
        counts = prepared.token_counts.astype(np.float64)
        return counts / counts.sum()

    @staticmethod
    def generalized_kl(p, q):
        p, q = np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64)
        if p.shape != q.shape or np.any(p < 0) or np.any(q < 0) or not np.isfinite(p).all() or not np.isfinite(q).all():
            raise ValueError("Invalid generalized KL arguments")
        if np.any((q == 0) & (p > 0)):
            raise ValueError("Positive mass outside KL reference support")
        positive = p > 0
        value = float(np.sum(p[positive] * np.log(p[positive] / q[positive])) + np.sum(q - p))
        if value < -1e-10:
            raise ValueError("Negative generalized KL")
        return max(value, 0.)

    def score_transport(self, gamma, cost_matrix, a, b, *, empty_side=False):
        gamma, cost_matrix = np.asarray(gamma), np.asarray(cost_matrix)
        if (gamma.shape != (len(a), len(b)) or cost_matrix.shape != gamma.shape
                or not np.isfinite(cost_matrix).all() or np.any(cost_matrix < 0)):
            raise ValueError("Transport plan/cost dimensions or values differ from marginals")
        if not np.isfinite(gamma).all() or np.any(gamma < 0):
            raise ValueError("Invalid UOT transport plan")
        transport = self.transport_cost(gamma, cost_matrix)
        source_kl = self.generalized_kl(gamma.sum(axis=1), a)
        target_kl = self.generalized_kl(gamma.sum(axis=0), b)
        coupling_kl = self.generalized_kl(gamma, a[:, None] * b[None, :])
        semantic = transport + self.uot_config.reg_m * (source_kl + target_kl)
        full = semantic + self.uot_config.reg * coupling_kl
        if not all(np.isfinite(value) for value in (transport, semantic, full)):
            raise ValueError("Non-finite UOT objective")
        legacy_transport = float(bool(len(a)) != bool(len(b))) if empty_side else transport
        scores = dict(transport_cost=legacy_transport, semantic_cost=semantic, full_cost=full,
                      transport_mass=float(gamma.sum()), empty_side=empty_side,
                      routing_score=self.uot_config.routing_score,
                      uot_terms=dict(transport=transport, source_kl=source_kl, target_kl=target_kl,
                                     coupling_kl=coupling_kl), uot_config=self.metadata())
        scores["routing_cost"] = scores[{"transport": "transport_cost", "semantic": "semantic_cost", "full": "full_cost"}[self.uot_config.routing_score]]
        return scores

    @staticmethod
    def _compute_cost_matrix(prev_embeddings: np.ndarray, next_embeddings: np.ndarray) -> np.ndarray:
        if prev_embeddings.ndim != 2 or next_embeddings.ndim != 2:
            raise ValueError(
                "Embeddings must be 2D arrays, "
                f"got prev shape {prev_embeddings.shape} and next shape {next_embeddings.shape}"
            )
        if prev_embeddings.shape[1] != next_embeddings.shape[1]:
            raise ValueError(
                "Embedding dimension mismatch: "
                f"prev={prev_embeddings.shape[1]}, next={next_embeddings.shape[1]}. "
                "Use one embedding model for all chunks in a diff run."
            )
        cosine_sim = prev_embeddings @ next_embeddings.T
        cost = 1.0 - np.clip(cosine_sim, -1.0, 1.0)
        return cost

    @staticmethod
    def _thresholds_to_dict(thresholds: ThresholdConfig) -> Dict[str, float]:
        return {
            "keep_distance": thresholds.keep_distance,
            "modify_low": thresholds.modify_low,
            "modify_high": thresholds.modify_high,
            "flow_ratio": thresholds.flow_ratio,
            "weak_flow_ratio": thresholds.weak_flow_ratio,
        }

    @staticmethod
    def _uniform_weights(size: int) -> np.ndarray:
        return np.ones(size, dtype=np.float64) / size

    def _resolve_thresholds(self, cost_matrix: np.ndarray) -> ThresholdConfig:
        if self.threshold_mode == "default":
            return self.threshold_config

        flattened = cost_matrix.reshape(-1)
        q15 = float(np.quantile(flattened, 0.15))
        q50 = float(np.quantile(flattened, 0.50))
        q85 = float(np.quantile(flattened, 0.85))

        keep_distance = min(max(q15, 0.02), 0.20)
        modify_low = max(keep_distance, q15)
        modify_high = max(modify_low + 1e-6, min(q85, 0.75))
        flow_ratio = 0.50 if q50 < 0.45 else 0.60
        weak_flow_ratio = 0.20

        return ThresholdConfig(
            keep_distance=keep_distance,
            modify_low=modify_low,
            modify_high=modify_high,
            flow_ratio=flow_ratio,
            weak_flow_ratio=weak_flow_ratio,
        )

    def _solve_transport(self, a: np.ndarray, b: np.ndarray, cost_matrix: np.ndarray) -> np.ndarray:
        gamma = ot.unbalanced.sinkhorn_unbalanced(
            a,
            b,
            cost_matrix,
            reg=self.uot_config.reg,
            reg_m=self.uot_config.reg_m,
            reg_type="kl",
            c=a[:, None] * b[None, :],
        )
        return gamma

    def _best_column(self, row: np.ndarray) -> int:
        return int(np.argmax(row))

    def _best_row(self, col: np.ndarray) -> int:
        return int(np.argmax(col))

    def _row_flow_ratio(self, row: np.ndarray, row_index: int) -> float:
        row_mass = float(row.sum())
        return float(row[row_index] / row_mass) if row_mass > 0 else 0.0

    @staticmethod
    def _confidence_from_distance_and_flow(distance: float, flow_ratio: float) -> float:
        return float(max(0.0, min(1.0, (1.0 - distance) * flow_ratio)))

    @staticmethod
    def transport_cost(gamma: np.ndarray, cost_matrix: np.ndarray) -> float:
        return float(np.sum(gamma * cost_matrix))

    def diff_pair(self, prev_prompt: str, next_prompt: str) -> Dict:
        if self.chunker is None:
            raise ValueError("diff_pair requires a chunker; use diff_chunked_pair for cached chunks")
        prev_chunks = self.chunker.extract_chunks(prev_prompt)
        next_chunks = self.chunker.extract_chunks(next_prompt)
        return self.diff_chunked_pair(prev_prompt, prev_chunks, next_prompt, next_chunks)

    def diff_chunked_pair(
        self,
        prev_prompt: str,
        prev_chunks: List[Chunk],
        next_prompt: str,
        next_chunks: List[Chunk],
        *, prev_prepared: PreparedChunks | None = None, next_prepared: PreparedChunks | None = None,
        include_chunk_indices: bool = False,
    ) -> Dict:
        pair_diff, _ = self._diff_chunked_pair_with_transport(
            prev_prompt,
            prev_chunks,
            next_prompt,
            next_chunks,
            prev_prepared=prev_prepared, next_prepared=next_prepared,
            include_chunk_indices=include_chunk_indices,
        )
        return pair_diff

    def _diff_chunked_pair_with_transport(
        self,
        prev_prompt: str,
        prev_chunks: List[Chunk],
        next_prompt: str,
        next_chunks: List[Chunk],
        *, prev_prepared: PreparedChunks | None = None, next_prepared: PreparedChunks | None = None,
        include_chunk_indices: bool = False,
    ) -> tuple[Dict, float]:
        if not prev_chunks or not next_chunks:
            return self._diff_pair_with_empty_side(
                prev_prompt,
                prev_chunks,
                next_prompt,
                next_chunks,
                prev_prepared=prev_prepared, next_prepared=next_prepared,
            )

        prev_normalized = {c.normalized for c in prev_chunks}

        prev_texts = [c.text for c in prev_chunks]
        next_texts = [c.text for c in next_chunks]

        prev_prepared = prev_prepared if prev_prepared is not None else self.prepare_chunks(prev_chunks)
        next_prepared = next_prepared if next_prepared is not None else self.prepare_chunks(next_chunks)
        for prepared, texts in [(prev_prepared, prev_texts), (next_prepared, next_texts)]:
            prepared.validate(self.uot_config.mass_mode == "token_count")
            if prepared.texts != tuple(texts):
                raise ValueError("Prepared embeddings do not match chunk text/order")
        prev_emb, next_emb = prev_prepared.embeddings, next_prepared.embeddings
        a, b = self._weights(prev_prepared), self._weights(next_prepared)

        cost = self._compute_cost_matrix(prev_emb, next_emb)
        thresholds = self._resolve_thresholds(cost)
        gamma = self._solve_transport(a, b, cost)
        diagnostics = self.score_transport(gamma, cost, a, b)
        transport_cost = diagnostics["transport_cost"]

        keep_items = []
        modify_items = []
        delete_items = []
        add_items = []

        matched_next_indices = set()

        for i, prev_chunk in enumerate(prev_chunks):
            row = gamma[i, :]
            j = self._best_column(row)
            target_chunk = next_chunks[j]
            dist = float(cost[i, j])
            row_mass = float(row.sum())
            top_flow = float(row[j])
            flow_ratio = top_flow / row_mass if row_mass > 0 else 0.0
            conf = self._confidence_from_distance_and_flow(dist, flow_ratio)
            indices = (
                {"from_chunk_index": prev_chunk.index, "to_chunk_index": target_chunk.index}
                if include_chunk_indices else {}
            )

            if flow_ratio >= thresholds.flow_ratio and dist <= thresholds.keep_distance:
                matched_next_indices.add(j)
                keep_items.append(
                    {
                        "from": prev_chunk.text,
                        "to": target_chunk.text,
                        "distance": dist,
                        "flow": top_flow,
                        "flow_ratio": flow_ratio,
                        "confidence": conf,
                        **indices,
                    }
                )
                continue

            if (
                flow_ratio >= thresholds.flow_ratio
                and thresholds.modify_low <= dist <= thresholds.modify_high
            ):
                matched_next_indices.add(j)
                modify_items.append(
                    {
                        "from": prev_chunk.text,
                        "to": target_chunk.text,
                        "distance": dist,
                        "flow": top_flow,
                        "flow_ratio": flow_ratio,
                        "confidence": conf,
                        **indices,
                    }
                )
                continue

            delete_items.append(
                {
                    "chunk": prev_chunk.text,
                    "best_match": target_chunk.text,
                    "distance": dist,
                    "flow": top_flow,
                    "flow_ratio": flow_ratio,
                    "confidence": conf,
                }
            )

        for j, next_chunk in enumerate(next_chunks):
            col = gamma[:, j]
            i = self._best_row(col)
            col_mass = float(col.sum())
            top_flow = float(col[i])
            flow_ratio = top_flow / col_mass if col_mass > 0 else 0.0
            dist = float(cost[i, j])
            conf = self._confidence_from_distance_and_flow(dist, flow_ratio)
            is_novel_chunk = next_chunk.normalized not in prev_normalized

            if j in matched_next_indices:
                continue

            if (
                flow_ratio < thresholds.weak_flow_ratio
                or dist > thresholds.modify_high
                or (is_novel_chunk and dist > thresholds.keep_distance)
            ):
                add_items.append(
                    {
                        "chunk": next_chunk.text,
                        "best_source": prev_chunks[i].text,
                        "distance": dist,
                        "flow": top_flow,
                        "flow_ratio": flow_ratio,
                        "confidence": conf,
                    }
                )

        return {
            "prev_prompt": prev_prompt,
            "next_prompt": next_prompt,
            "num_prev_chunks": len(prev_chunks),
            "num_next_chunks": len(next_chunks),
            "transport_cost": transport_cost,
            **diagnostics,
            "prev_token_counts": prev_prepared.token_counts.tolist() if prev_prepared.token_counts is not None else None,
            "next_token_counts": next_prepared.token_counts.tolist() if next_prepared.token_counts is not None else None,
            "prev_weights": a.tolist(), "next_weights": b.tolist(),
            "threshold_mode": self.threshold_mode,
            "thresholds": self._thresholds_to_dict(thresholds),
            "keep": keep_items,
            "modify": modify_items,
            "delete": delete_items,
            "add": add_items,
        }, transport_cost

    def _diff_pair_with_empty_side(
        self,
        prev_prompt: str,
        prev_chunks: List[Chunk],
        next_prompt: str,
        next_chunks: List[Chunk],
        *, prev_prepared: PreparedChunks | None = None, next_prepared: PreparedChunks | None = None,
    ) -> tuple[Dict, float]:
        delete_items = [
            {
                "chunk": chunk.text,
                "best_match": "",
                "distance": 1.0,
                "flow": 0.0,
                "flow_ratio": 0.0,
                "confidence": 0.0,
            }
            for chunk in prev_chunks
        ]
        add_items = [
            {
                "chunk": chunk.text,
                "best_source": "",
                "distance": 1.0,
                "flow": 0.0,
                "flow_ratio": 0.0,
                "confidence": 0.0,
            }
            for chunk in next_chunks
        ]
        transport_cost = 0.0 if not delete_items and not add_items else 1.0
        # Empty-side scores have a zero plan, not the legacy transport sentinel.
        prev_counts = self._empty_side_counts(prev_chunks, prev_prepared)
        next_counts = self._empty_side_counts(next_chunks, next_prepared)
        def weights(chunks, counts):
            if not chunks:
                return np.empty(0)
            return (np.asarray(counts, dtype=float) / sum(counts) if self.uot_config.mass_mode == "token_count"
                    else self._uniform_weights(len(chunks)))
        a, b = weights(prev_chunks, prev_counts), weights(next_chunks, next_counts)
        diagnostics = self.score_transport(np.zeros((len(a), len(b))), np.zeros((len(a), len(b))), a, b, empty_side=True)
        return {
            "prev_prompt": prev_prompt,
            "next_prompt": next_prompt,
            "num_prev_chunks": len(prev_chunks),
            "num_next_chunks": len(next_chunks),
            "transport_cost": transport_cost,
            **diagnostics,
            "prev_token_counts": prev_counts, "next_token_counts": next_counts,
            "prev_weights": a.tolist(), "next_weights": b.tolist(),
            "threshold_mode": self.threshold_mode,
            "thresholds": self._thresholds_to_dict(self.threshold_config),
            "keep": [],
            "modify": [],
            "delete": delete_items,
            "add": add_items,
        }, transport_cost

    def _empty_side_counts(self, chunks, prepared=None):
        if prepared is not None:
            prepared.validate(self.uot_config.mass_mode == "token_count")
            if prepared.texts != tuple(c.text for c in chunks):
                raise ValueError("Prepared embeddings do not match chunk text/order")
            return prepared.token_counts.tolist() if prepared.token_counts is not None else None
        if not chunks:
            return []
        counter = getattr(self.embedder, "count_tokens", None)
        counts = counter([c.text for c in chunks]) if callable(counter) else None
        if counts is None:
            if self.uot_config.mass_mode == "token_count":
                raise ValueError("token_count mass requires count_tokens(texts)")
            return None
        counts = np.asarray(counts)
        if counts.shape != (len(chunks),) or counts.dtype.kind not in "iu" or np.any(counts <= 0):
            raise ValueError("Nonempty chunks require positive integer token counts")
        return counts.tolist()

    def diff_sequence(self, prompts: List[str], include_summary: bool = False) -> Dict:
        pair_results = []
        for idx in range(len(prompts) - 1):
            pair_diff = self.diff_pair(prompts[idx], prompts[idx + 1])
            pair_diff["pair_index"] = idx
            pair_results.append(pair_diff)

        result = {"num_prompts": len(prompts), "num_pairs": len(pair_results), "pairs": pair_results, "uot_config": self.metadata()}

        if include_summary:
            result["summary"] = self._build_summary(pair_results)

        return result

    def diff_chunked_sequence(
        self,
        items: List[ChunkedPrompt],
        include_summary: bool = False,
        prepared: list[PreparedChunks] | None = None,
    ) -> Dict:
        if prepared is not None and len(prepared) != len(items):
            raise ValueError("Prepared prompt coverage mismatch")
        pair_results = []
        description = "UOT pairs" if prepared is not None else "Embedding + UOT"
        for idx in progress(range(max(0, len(items) - 1)), desc=description, unit="pair"):
            prev_item = items[idx]
            next_item = items[idx + 1]
            pair_diff = self.diff_chunked_pair(
                prev_item.prompt,
                prev_item.chunks,
                next_item.prompt,
                next_item.chunks,
                **({"prev_prepared": prepared[idx], "next_prepared": prepared[idx + 1]} if prepared is not None else {}),
            )
            pair_diff["pair_index"] = idx
            pair_diff["prev_row_index"] = prev_item.row_index
            pair_diff["next_row_index"] = next_item.row_index
            pair_results.append(pair_diff)

        result = {"num_prompts": len(items), "num_pairs": len(pair_results), "pairs": pair_results, "uot_config": self.metadata()}

        if include_summary:
            result["summary"] = self._build_summary(pair_results)

        return result

    def transport_changepoint_records(
        self,
        items: List[ChunkedPrompt],
        config: ChangepointConfig = ChangepointConfig(),
    ) -> List[Dict]:
        if len(items) < 2:
            raise ValueError("At least 2 chunked prompts are required for transport statistics")

        records = []
        mean = None
        variance = 0.0

        for idx in range(len(items) - 1):
            prev_item = items[idx]
            next_item = items[idx + 1]
            pair_diff, current_cost = self._diff_chunked_pair_with_transport(
                prev_item.prompt,
                prev_item.chunks,
                next_item.prompt,
                next_item.chunks,
            )
            current_cost = pair_diff["routing_cost"]

            delete_count = len(pair_diff["delete"])
            add_count = len(pair_diff["add"])
            num_prev_chunks = int(pair_diff["num_prev_chunks"])
            num_next_chunks = int(pair_diff["num_next_chunks"])
            delete_ratio_prev = (
                delete_count / num_prev_chunks if num_prev_chunks > 0 else math.nan
            )
            add_ratio_next = add_count / num_next_chunks if num_next_chunks > 0 else math.nan

            if mean is None:
                mean_prev = math.nan
                variance_prev = math.nan
                std_prev = math.nan
                upper_bound = math.nan
                cost_spike = False
                mean = current_cost
                variance = 0.0
            else:
                mean_prev = mean
                variance_prev = variance
                std_prev = math.sqrt(max(variance_prev, 0.0))
                upper_bound = mean_prev + config.k * std_prev
                cost_spike = current_cost > upper_bound
                mean = config.alpha * current_cost + (1.0 - config.alpha) * mean_prev
                variance = (
                    config.beta * (current_cost - mean) ** 2
                    + (1.0 - config.beta) * variance_prev
                )

            action_spike = (
                delete_count >= config.min_delete_count
                and add_count >= config.min_add_count
            )
            changepoint = bool(cost_spike and action_spike)

            records.append(
                {
                    "pair_index": idx,
                    "prev_row_index": prev_item.row_index,
                    "next_row_index": next_item.row_index,
                    "num_prev_chunks": num_prev_chunks,
                    "num_next_chunks": num_next_chunks,
                    "transport_cost": pair_diff["transport_cost"],
                    "semantic_cost": pair_diff["semantic_cost"], "full_cost": pair_diff["full_cost"],
                    "routing_cost": current_cost, "routing_score": self.uot_config.routing_score,
                    "uot_mass_mode": self.uot_config.mass_mode,
                    "mean_prev": mean_prev,
                    "variance_prev": variance_prev,
                    "std_prev": std_prev,
                    "upper_bound": upper_bound,
                    "mean": mean,
                    "variance": variance,
                    "std": math.sqrt(max(variance, 0.0)),
                    "delete_count": delete_count,
                    "add_count": add_count,
                    "delete_ratio_prev": delete_ratio_prev,
                    "add_ratio_next": add_ratio_next,
                    "cost_spike": bool(cost_spike),
                    "action_spike": bool(action_spike),
                    "changepoint": changepoint,
                    "prev_user_name": "",
                    "next_user_name": "",
                    "target_switch": False,
                }
            )

        return records

    def write_transport_changepoint_csv(
        self,
        items: List[ChunkedPrompt],
        output_csv: str | Path,
        config: ChangepointConfig = ChangepointConfig(),
    ) -> List[Dict]:
        records = self.transport_changepoint_records(items, config=config)
        write_transport_changepoint_csv(records, output_csv)
        return records

    @staticmethod
    def _build_summary(pair_results: List[Dict]) -> Dict:
        keep_count = sum(len(p["keep"]) for p in pair_results)
        modify_count = sum(len(p["modify"]) for p in pair_results)
        delete_count = sum(len(p["delete"]) for p in pair_results)
        add_count = sum(len(p["add"]) for p in pair_results)
        return {
            "keep_count": keep_count,
            "modify_count": modify_count,
            "delete_count": delete_count,
            "add_count": add_count,
            "pair_count": len(pair_results),
        }


def write_transport_changepoint_csv(records: List[Dict], output_csv: str | Path) -> None:
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRANSPORT_STATS_COLUMNS)
        writer.writeheader()
        for record in records:
            writer.writerow({column: record[column] for column in TRANSPORT_STATS_COLUMNS})
