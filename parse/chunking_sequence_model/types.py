"""Standalone extractive output types; no imports from the online pipeline."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Chunk:
    text: str
    normalized: str
    start_char: int
    end_char: int
    index: int


@dataclass(frozen=True)
class ChunkedPrompt:
    row_index: int
    prompt: str
    chunks: list[Chunk]


def chunked_prompt_to_dict(item: ChunkedPrompt) -> dict:
    return asdict(item)
