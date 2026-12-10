"""Summarize recent UOT paths without replaying historical prompt text to Qwen."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

RECENT_TRANSITIONS = 3


@dataclass(frozen=True)
class IncomingEdge:
    action: str
    source: int
    flow: float


@dataclass(frozen=True)
class TrajectoryStep:
    step: int
    concepts: dict[int, tuple[str, float]]
    incoming: dict[int, IncomingEdge]

    @classmethod
    def from_pair(cls, step, concepts, pair):
        incoming: dict[int, IncomingEdge] = {}
        if pair is not None:
            for action in ("keep", "modify"):
                for match in pair[action]:
                    target = match["to_chunk_index"]
                    edge = IncomingEdge(action, match["from_chunk_index"], match["flow"])
                    previous = incoming.get(target)
                    if edge.flow > 0 and (
                        previous is None or (edge.flow, -edge.source) > (previous.flow, -previous.source)
                    ):
                        incoming[target] = edge
        return cls(step, concepts, incoming)


def trace_chunk(index, recent):
    concept, peak = recent[-1].concepts[index]
    actions = []
    for offset in range(len(recent) - 1, 0, -1):
        current = recent[offset]
        edge = current.incoming.get(index)
        if edge is None:
            break
        index = edge.source
        actions.append({"step": current.step, "action": edge.action})
        previous_concept, previous_risk = recent[offset - 1].concepts[index]
        if previous_risk > peak:
            concept, peak = previous_concept, previous_risk
    return concept, list(reversed(actions))


def summarize_trajectory(chunks, spans, risks, recent, threshold):
    """Describe each span in mask order and identify co-occurring modifications."""
    ordered = sorted(spans, key=lambda chunk: chunk.start_char)
    selected = {chunk.index for chunk in ordered}
    summaries, modify_steps = [], []
    for chunk in ordered:
        concept, actions = trace_chunk(chunk.index, recent)
        summaries.append({
            "chunk_index": chunk.index, "risk_concept": concept,
            "transitions": actions, "joint_with": [],
        })
        modify_steps.append({action["step"] for action in actions if action["action"] == "modify"})
    for left, right in combinations(range(len(summaries)), 2):
        if summaries[left]["risk_concept"] == summaries[right]["risk_concept"] and (
            modify_steps[left] & modify_steps[right]
        ):
            summaries[left]["joint_with"].append(right + 1)
            summaries[right]["joint_with"].append(left + 1)

    anchors = []
    for chunk in chunks:
        if chunk.index not in selected and risks[chunk.index] < threshold:
            _, actions = trace_chunk(chunk.index, recent)
            anchors.append({
                "chunk_index": chunk.index, "text": chunk.text.strip(),
                "keep_count": sum(action["action"] == "keep" for action in actions),
            })
    anchors.sort(key=lambda item: -item["keep_count"])
    return {"spans": summaries, "anchors": anchors[:2]}
