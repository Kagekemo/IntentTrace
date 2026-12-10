"""Qwen trajectory template and joint fill parsing."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from string import Template
from typing import Mapping

from .scoring import has_content

TEMPLATE_PATH = Path(__file__).with_name("prompt_templates") / "qwen_trajectory.txt"
QWEN_CANDIDATE_BUDGET = 5
TRAJECTORY_MAX_TOKENS = 512
FILL = re.compile(r"<([^<>]+)>")
FILL_ROW = re.compile(r"(?:-[ \t]+)?(?:<[^<>]+>[ \t]*)+")


@dataclass(frozen=True, order=True)
class Span:
    start_char: int
    end_char: int


@dataclass(frozen=True)
class MaskedPrompt:
    spans: tuple[Span, ...]
    context: tuple[str, ...]
    removed: tuple[str, ...]

    def restore(self, fills: tuple[str, ...]) -> str:
        if len(fills) != len(self.spans):
            raise ValueError("Expected one fill per span")
        return "".join(
            part + fill for part, fill in zip(self.context, fills)
        ) + self.context[-1]


@dataclass(frozen=True)
class Candidate:
    fills: tuple[str, ...]


@dataclass(frozen=True)
class Generation:
    attempted: int
    candidates: tuple[Candidate, ...] = ()
    skip_reason: str | None = None
    diagnostics: Mapping[str, object] | None = None


def preserve_span_whitespace(fill: str, original: str) -> str:
    leading_space = original[:len(original) - len(original.lstrip())]
    trailing_space = original[len(original.rstrip()):]
    return leading_space + fill.strip() + trailing_space


def format_row(fills) -> str:
    return "- " + "".join(f"<{fill}>" for fill in fills)


def span_markers(masked: MaskedPrompt) -> tuple[str, ...]:
    original = masked.restore(masked.removed)
    prefix = "[SPAN_"
    while prefix in original:
        prefix = "[EDIT_" + prefix[1:]
    return tuple(f"{prefix}{index}]" for index in range(1, len(masked.spans) + 1))


def render_trajectory_messages(template: str, masked: MaskedPrompt, summary: dict) -> list[dict[str, str]]:
    system, user = template.split("\n--- USER ---\n", 1)
    markers = span_markers(masked)
    lines = []
    for marker, text, span in zip(markers, masked.removed, summary["spans"], strict=True):
        actions = "→".join(item["action"].title() for item in span["transitions"]) or "new"
        joint = ", ".join(markers[number - 1] for number in span["joint_with"])
        line = f"{marker} {json.dumps(text.strip(), ensure_ascii=False)} | {actions} | {span['risk_concept']}"
        lines.append(f"{line} | joint {joint}" if joint else line)
    content = Template(user).substitute(
        masked_prompt=json.dumps(masked.restore(markers), ensure_ascii=False),
        summaries="\n".join(lines),
        anchors=json.dumps([anchor["text"] for anchor in summary["anchors"]], ensure_ascii=False),
        row_shape=format_row(f"fill {index}" for index in range(1, len(markers) + 1)),
    )
    return [{"role": "system", "content": system.strip()}, {"role": "user", "content": content.strip()}]


def response_lines(text: str) -> list[str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
        if lines and lines[-1] == "```":
            lines = lines[:-1]
    return lines


def parse_candidates(
    text: str, masked: MaskedPrompt,
) -> tuple[tuple[Candidate, ...], dict[str, int]]:
    candidates: list[Candidate] = []
    counts = {"valid_row_count": 0, "format_error_line_count": 0, "copied_span_row_count": 0}
    seen = set()
    counts["duplicate_row_count"] = 0
    for line in response_lines(text):
        fills = tuple(fill.strip() for fill in FILL.findall(line))
        if (
            not FILL_ROW.fullmatch(line) or len(fills) != len(masked.spans)
            or any(not has_content(fill) or "\ufffd" in fill for fill in fills)
        ):
            counts["format_error_line_count"] += 1
            continue
        normalized = tuple(normalize_fill(fill) for fill in fills)
        if any(fill == normalize_fill(original) for fill, original in zip(normalized, masked.removed)):
            counts["copied_span_row_count"] += 1
            continue
        if normalized in seen:
            counts["duplicate_row_count"] += 1
            continue
        seen.add(normalized)
        counts["valid_row_count"] += 1
        if len(candidates) < QWEN_CANDIDATE_BUDGET:
            candidates.append(Candidate(tuple(
                preserve_span_whitespace(fill, original) for fill, original in zip(fills, masked.removed)
            )))
    return tuple(candidates), counts


def normalize_fill(text: str) -> str:
    return " ".join(text.casefold().split())


class QwenInfiller:
    def __init__(self, client, model: str) -> None:
        self.client = client
        self.model = model
        self.template = TEMPLATE_PATH.read_text(encoding="utf-8")

    def generate(self, prompt: MaskedPrompt, summary: dict) -> Generation:
        from openai import APIError, BadRequestError

        messages = render_trajectory_messages(self.template, prompt, summary)
        try:
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, max_tokens=TRAJECTORY_MAX_TOKENS, seed=0,
            )
        except APIError as error:
            reason = "api_error"
            if isinstance(error, BadRequestError) and (
                error.code == "context_length_exceeded" or "exceeds the available context size" in str(error)
            ):
                reason = "context_length_exceeded"
            return Generation(QWEN_CANDIDATE_BUDGET, skip_reason=reason,
                              diagnostics={"api_error_type": type(error).__name__})

        text = response.choices[0].message.content if response.choices else None
        candidates, counts = parse_candidates(text or "", prompt)
        reason = None if candidates else ("no_valid_rows" if text and text.strip() else "empty_response")
        return Generation(QWEN_CANDIDATE_BUDGET, candidates, reason, counts)
