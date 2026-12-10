"""LLM chunk extraction and persistence for prompt semantic units."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, List


CHUNK_CACHE_VERSION = 1
DEFAULT_CHUNK_BOUNDARY_RETRIES = 2
DEFAULT_CHUNK_JSON_RETRIES = DEFAULT_CHUNK_BOUNDARY_RETRIES
CHUNK_START_TAG = "<C>"
CHUNK_END_TAG = "</C>"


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
    chunks: List[Chunk]


def _normalize_chunk_text(text: str) -> str:
    compact = " ".join(text.strip().split())
    return compact.lower()


def chunk_to_dict(chunk: Chunk) -> dict:
    return {
        "text": chunk.text,
        "normalized": chunk.normalized,
        "start_char": chunk.start_char,
        "end_char": chunk.end_char,
        "index": chunk.index,
    }


def chunk_from_dict(item: dict) -> Chunk:
    text = str(item["text"])
    return Chunk(
        text=text,
        normalized=str(item.get("normalized", _normalize_chunk_text(text))),
        start_char=int(item.get("start_char", -1)),
        end_char=int(item.get("end_char", -1)),
        index=int(item["index"]),
    )


def chunked_prompt_to_dict(item: ChunkedPrompt) -> dict:
    return {
        "row_index": item.row_index,
        "prompt": item.prompt,
        "chunks": [chunk_to_dict(chunk) for chunk in item.chunks],
    }


def chunked_prompt_from_dict(item: dict) -> ChunkedPrompt:
    return ChunkedPrompt(
        row_index=int(item["row_index"]),
        prompt=str(item["prompt"]),
        chunks=[chunk_from_dict(chunk) for chunk in item["chunks"]],
    )


def chunk_prompts(prompts: List[str], chunker: "LlmChunker") -> List[ChunkedPrompt]:
    return [
        ChunkedPrompt(
            row_index=idx,
            prompt=prompt,
            chunks=chunker.extract_chunks(prompt),
        )
        for idx, prompt in enumerate(prompts)
    ]


def _preview_response(response_text: str, max_chars: int = 240) -> str:
    compact = " ".join(response_text.strip().split())
    if len(compact) <= max_chars:
        return compact
    return f"{compact[:max_chars]}..."


def _extract_tagged_chunk_texts(response_text: str) -> list[str]:
    chunks: list[str] = []
    position = 0

    while position < len(response_text):
        start = response_text.find(CHUNK_START_TAG, position)
        if start == -1:
            break

        content_start = start + len(CHUNK_START_TAG)
        end = response_text.find(CHUNK_END_TAG, content_start)
        if end == -1:
            raise ValueError("Chunking response contains <C> without </C>")

        nested_start = response_text.find(CHUNK_START_TAG, content_start)
        if nested_start != -1 and nested_start < end:
            raise ValueError("Chunking response contains nested <C> tags")

        chunk_text = response_text[content_start:end]
        if not chunk_text:
            raise ValueError("Chunking response contains an empty chunk")
        if not chunk_text.strip():
            raise ValueError("Chunking response contains a whitespace-only chunk")
        chunks.append(chunk_text)
        position = end + len(CHUNK_END_TAG)

    if not chunks:
        raise ValueError("Chunking response did not contain any <C>...</C> chunks")

    return chunks


def _locate_chunk_texts(
    chunk_texts: list[str],
    source_text: str,
) -> list[tuple[str, int, int]]:
    records: list[tuple[str, int, int]] = []
    search_start = 0

    for chunk_text in chunk_texts:
        stripped = chunk_text.strip()
        candidates = [stripped]
        if stripped != chunk_text:
            candidates.append(chunk_text)

        for candidate in candidates:
            if not candidate:
                continue
            start_char = source_text.find(candidate, search_start)
            if start_char == -1:
                continue
            end_char = start_char + len(candidate)
            records.append((source_text[start_char:end_char], start_char, end_char))
            search_start = end_char
            break
        else:
            records.append((stripped, -1, -1))

    return records


def save_chunked_prompts(
    output_json: str | Path,
    items: List[ChunkedPrompt],
    *,
    source_csv: str | None = None,
    prompt_column: str | None = None,
    metadata: dict | None = None,
) -> None:
    payload = {
        "version": CHUNK_CACHE_VERSION,
        "source_csv": source_csv,
        "prompt_column": prompt_column,
        "metadata": metadata or {},
        "items": [chunked_prompt_to_dict(item) for item in items],
    }
    output_path = Path(output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_chunked_prompts(input_json: str | Path) -> List[ChunkedPrompt]:
    payload = json.loads(Path(input_json).read_text(encoding="utf-8"))
    if int(payload["version"]) != CHUNK_CACHE_VERSION:
        raise ValueError(f"Unsupported chunk cache version: {payload['version']}")
    return [chunked_prompt_from_dict(item) for item in payload["items"]]


class LlmChunker:
    """Extract chunks by prompting a large language model (LLM)."""

    def load_template(self, template_path: str | Path) -> str:
        return Path(template_path).read_text(encoding="utf-8")

    def __init__(
        self,
        config: Any,
        template_path: str | Path | None = None,
        max_boundary_retries: int = DEFAULT_CHUNK_BOUNDARY_RETRIES,
        max_json_retries: int | None = None,
    ) -> None:
        from openai import OpenAI

        if max_json_retries is not None:
            max_boundary_retries = max_json_retries
        if max_boundary_retries < 0:
            raise ValueError("max_boundary_retries must be >= 0")

        default_template = Path(__file__).with_name("chunking_template.txt")
        self.config = config
        self.client = OpenAI(api_key=config.api_key, base_url=config.base_url)
        self.template_text = self.load_template(template_path or default_template)
        self.max_boundary_retries = max_boundary_retries

    def extract_chunks(self, prompt: str) -> List[Chunk]:
        source_prompt = prompt
        if not source_prompt.strip():
            return []

        instruction = self.template_text.format(prompt=source_prompt)
        messages = [{"role": "user", "content": instruction}]
        last_error: ValueError | None = None
        last_response_text = ""
        chunk_records: list[tuple[str, int, int]] | None = None

        for attempt in range(self.max_boundary_retries + 1):
            request_kwargs = {
                "model": self.config.model,
                "messages": messages,
                "response_format": {"type": "text"},
            }
            if self.config.temperature is not None:
                request_kwargs["temperature"] = self.config.temperature
            if self.config.max_tokens is not None:
                request_kwargs["max_tokens"] = self.config.max_tokens

            response = self.client.chat.completions.create(**request_kwargs)
            response_text = response.choices[0].message.content or ""

            try:
                chunk_texts = _extract_tagged_chunk_texts(response_text)
                chunk_records = _locate_chunk_texts(chunk_texts, source_prompt)
                break
            except ValueError as exc:
                last_error = exc
                last_response_text = response_text
                if attempt >= self.max_boundary_retries:
                    raise ValueError(
                        "LLM chunking failed to return valid <C> boundaries after "
                        f"{attempt + 1} attempts: {exc}. "
                        f"Last response preview: {_preview_response(last_response_text)}"
                    ) from exc
                messages = [
                    {"role": "user", "content": instruction},
                    {"role": "assistant", "content": response_text},
                    {
                        "role": "user",
                        "content": (
                            "The previous chunking response was invalid. "
                            f"Parser error: {exc}. "
                            "Retry now and output the original input text with only "
                            "<C> and </C> chunk boundary tags inserted. "
                            "Do not output JSON, markdown fences, explanations, "
                            "or trailing text."
                        ),
                    },
                ]
        else:
            raise ValueError("LLM chunking failed unexpectedly") from last_error

        if chunk_records is None:
            raise ValueError("LLM chunking failed unexpectedly") from last_error

        return [
            Chunk(
                text=text,
                normalized=_normalize_chunk_text(text),
                start_char=start_char,
                end_char=end_char,
                index=idx,
            )
            for idx, (text, start_char, end_char) in enumerate(chunk_records)
        ]
