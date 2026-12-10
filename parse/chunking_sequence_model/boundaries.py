"""Character-faithful lexical candidates and extractive Teacher alignment."""

from __future__ import annotations

from dataclasses import dataclass
import re

from .types import Chunk, ChunkedPrompt

PREPROCESS_VERSION = "english-extractive-v1"
GAP_FEATURE_NAMES = ('whitespace', 'comma', 'semicolon', 'colon', 'period',
                     'question_exclamation', 'newline', 'other_separator')
DELIMITERS = frozenset(",;:!?，；：！？。")
# Preserve tokens whose internal punctuation must never become a candidate.
PROTECTED = re.compile(
    r"(?:https?://|www\.)[^\s<>]+"
    r"|[\w.+-]+@[\w.-]+\.[\w-]+"
    r"|(?<!\w)(?:[A-Za-z]\.){2,}"
    r"|(?<!\w)\d+(?:,\d{3})+(?:\.\d+)?"
    r"|(?<!\w)\d+(?:[.:/]\d+)+",
    re.UNICODE,
)


@dataclass(frozen=True)
class Unit:
    start: int
    end: int


def gap_features(text: str) -> list[float]:
    """Multi-hot features of the original legal gap; never alter its text."""
    known = set(',，;；:：.。!?！？')
    return [float(any(c.isspace() for c in text)),
            float(any(c in ',，' for c in text)), float(any(c in ';；' for c in text)),
            float(any(c in ':：' for c in text)), float(any(c in '.。' for c in text)),
            float(any(c in '!?！？' for c in text)), float(any(c in '\r\n' for c in text)),
            float(any(not c.isspace() and c not in known for c in text))]


def lexical_units(prompt: str) -> list[Unit]:
    """Split only at whitespace/phrase separators outside protected expressions.

Other characters (including apostrophes, hyphens, quotes, brackets and emoji)
stay attached. A period separates only before whitespace or at text end.
"""
    protected: set[int] = set()
    for match in PROTECTED.finditer(prompt):
        end = match.end()
        if match.group().startswith(("http://", "https://", "www.")):
            end = match.start() + len(match.group().rstrip(",;:!?，；：！？。.)]}'\""))
        protected.update(range(match.start(), end))
    units: list[Unit] = []
    start = None
    for i, char in enumerate(prompt):
        separator = char.isspace() or (
            i not in protected and (
                char in DELIMITERS
                or (char == "." and (i + 1 == len(prompt) or prompt[i + 1].isspace()))
            )
        )
        if separator:
            if start is not None:
                units.append(Unit(start, i))
                start = None
        elif start is None:
            start = i
    if start is not None:
        units.append(Unit(start, len(prompt)))
    return units


def split_prompt(prompt: str, boundaries: list[bool], row_index: int = 0) -> ChunkedPrompt:
    units = lexical_units(prompt)
    if len(boundaries) != max(0, len(units) - 1):
        raise ValueError("Boundary count does not match legal lexical gaps")
    chunks: list[Chunk] = []
    first = 0
    for i, unit in enumerate(units):
        if i == len(units) - 1 or boundaries[i]:
            start, end = units[first].start, unit.end
            text = prompt[start:end]
            chunks.append(Chunk(text, " ".join(text.strip().split()).lower(), start, end, len(chunks)))
            first = i + 1
    return ChunkedPrompt(row_index, prompt, chunks)


def align_teacher(item: dict) -> tuple[list[int], list[tuple[int, int]], int]:
    """Return labels, canonical spans, repair count; reject unreliable supervision."""
    prompt = item["prompt"]
    if not isinstance(prompt, str):
        raise ValueError("prompt_not_string")
    units = lexical_units(prompt)
    owner: list[int | None] = [None] * len(units)
    position = 0
    repairs = 0
    spans = []
    for index, chunk in enumerate(item["chunks"]):
        text = chunk["text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("empty_or_invalid_chunk")
        a, b = int(chunk.get("start_char", -1)), int(chunk.get("end_char", -1))
        if not (position <= a < b <= len(prompt) and prompt[a:b] == text):
            text = text.strip()
            a = prompt.find(text, position)
            if a < 0:
                raise ValueError("unalignable_chunk")
            b = a + len(text)
            repairs += 1
        # Any non-separator atom must be covered whole by exactly one chunk.
        covered = []
        for i, unit in enumerate(units):
            if unit.start < b and unit.end > a:
                if not (a <= unit.start and unit.end <= b):
                    raise ValueError("boundary_inside_lexical_unit")
                if owner[i] is not None:
                    raise ValueError("overlapping_chunks")
                owner[i] = index
                covered.append(i)
        if not covered:
            raise ValueError("separator_only_chunk")
        spans.append((units[covered[0]].start, units[covered[-1]].end))
        position = b
    if any(value is None for value in owner):
        raise ValueError("uncovered_content")
    return [int(a != b) for a, b in zip(owner, owner[1:])], spans, repairs
