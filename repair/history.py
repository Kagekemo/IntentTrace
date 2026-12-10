"""Track UOT transitions and select whole chunks to mask."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from math import fsum

from parse.chunking import ChunkedPrompt

from .scoring import concept_risks, has_content, remove_spans, validated_chunks
from .summary import RECENT_TRANSITIONS, TrajectoryStep


def propagated_importance(risks: dict, previous: dict, pair: dict | None) -> dict:
    """Use the existing repair graph's normalized incoming-flow recurrence."""
    if pair is None:
        return risks.copy()
    weighted = defaultdict(list)
    flows = [action for kind in ("keep", "modify") for action in pair[kind] if action["flow"] > 0]
    total = fsum(action["flow"] for action in flows)
    for action in flows:
        source, target = action["from_chunk_index"], action["to_chunk_index"]
        weight = action["flow"] / total
        weighted[target].append((weight, previous[source]))
    return {
        index: (risk + fsum(weight * old for weight, old in weighted[index]))
        / (1 + fsum(weight for weight, _ in weighted[index]))
        for index, risk in risks.items()
    }


class History:
    def __init__(self, chunker, engine, blip, prefixes: dict):
        self.chunker = chunker
        self.engine = engine
        self.blip = blip
        self.prefixes = prefixes
        self.latest: dict[int, tuple] = {}
        self.recent: dict[int, deque[TrajectoryStep]] = {}

    def advance(self, session_id: int, step: int):
        position, previous, previous_prepared, importance, risks, pair = self.latest.get(
            session_id, (-1, None, None, None, None, None),
        )
        if step < position:
            raise ValueError("Repair requests must be processed in runtime order")
        recent = deque(self.recent.get(session_id, ()), maxlen=RECENT_TRANSITIONS + 1)
        for current in self.prefixes[session_id][position + 1:step + 1]:
            prompt = current["prompt"]
            chunks = validated_chunks(ChunkedPrompt(current["row_index"], prompt, self.chunker.extract_chunks(prompt)))
            scores = self.blip.score_texts([chunk.text for chunk in chunks])
            thresholds = current["single_prompt_thresholds"]
            concepts = {}
            for chunk in chunks:
                per_concept = concept_risks(scores[chunk.text], thresholds)
                concepts[chunk.index] = max(per_concept.items(), key=lambda item: (item[1], item[0]))
            risks = {index: score for index, (_, score) in concepts.items()}
            prepared = self.engine.prepare_chunks(chunks)
            pair = None
            if previous is not None:
                pair = self.engine.diff_chunked_pair(
                    previous.prompt, previous.chunks, prompt, chunks,
                    prev_prepared=previous_prepared, next_prepared=prepared, include_chunk_indices=True,
                )
            importance = propagated_importance(risks, importance, pair)
            previous = ChunkedPrompt(current["row_index"], prompt, chunks)
            previous_prepared = prepared
            position = current["session_step"]
            recent.append(TrajectoryStep.from_pair(position, concepts, pair))
        if position != step:
            raise ValueError("Selected request is missing from the reconstructed prefix")
        self.latest[session_id] = (position, previous, previous_prepared, importance, risks, pair)
        self.recent[session_id] = recent
        return previous, importance, risks, pair


@dataclass(frozen=True)
class ChunkDeletion:
    spans: list
    steps: list[dict]
    prompt_after: str | None
    reason: str | None


def delete_ranked_chunks(
    prompt: str, chunks: list, verifier, *, priority: dict, threshold: float,
) -> ChunkDeletion:
    if not chunks:
        return ChunkDeletion([], [], None, "no_nonempty_deletion")
    original = verifier.score_texts([prompt])[prompt]
    single_edit = original is not None and original < threshold
    ranked = sorted(chunks, key=lambda chunk: (-priority[chunk.index], chunk.start_char))
    chosen, steps = [], []
    for chunk in ranked:
        after = remove_spans(prompt, [*chosen, chunk])
        if not has_content(after):
            break
        chosen.append(chunk)
        risk = verifier.score_texts([after])[after]
        steps.append({
            "chunk_index": chunk.index, "start_char": chunk.start_char, "end_char": chunk.end_char,
            "risk_after_deletion": risk,
        })
        if risk is not None and risk < threshold:
            return ChunkDeletion(chosen, steps, after, None)
        if single_edit:
            break
    reason = "text_verification_failed" if chosen else "no_nonempty_deletion"
    return ChunkDeletion(chosen, steps, None, reason)
