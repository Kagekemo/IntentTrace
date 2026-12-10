"""CLI for consecutive prompt semantic diff using persisted LLM chunks and UOT.

Inputs:
- CSV with a prompt column ordered by time; or
- precomputed chunk JSON produced by this CLI.

Outputs:
- optional chunk JSON cache;
- optional diff JSON with keep/add/delete/modify chunks for each consecutive pair.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from parse.chunking import (
    ChunkedPrompt,
    CHUNK_CACHE_VERSION,
    DEFAULT_CHUNK_BOUNDARY_RETRIES,
    LlmChunker,
    chunked_prompt_from_dict,
    load_chunked_prompts,
    save_chunked_prompts,
)
from parse.embedding import create_chunk_embedder
from defense_blip.utils import (
    DEFAULT_BATCH_SIZE as DEFAULT_BLIP_BATCH_SIZE,
    DEFAULT_BLIP_MODEL_ID,
    DEFAULT_MAX_LENGTH as DEFAULT_BLIP_MAX_LENGTH,
)
from parse.sensitive_scoring import (
    BlipSensitiveScorer,
    annotate_diff_with_sensitive_scores,
    compact_sensitive_diff_result,
)
from parse.uot_diff import PromptDiffEngine
from parse.uot_types import add_uot_arguments, config_from_args
from parse.embedding_cache import EmbeddingSnapshotCache, RequestEmbeddingCache, prepare_chunks
from parse.progress import add_progress_arguments, progress, progress_mode
from project import EMBEDDING_MODEL, MINILM_CHECKPOINT, model_location, resolve_cli_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Consecutive prompt semantic diff via UOT")
    add_progress_arguments(parser)
    add_uot_arguments(parser)
    from parse.chunker_factory import add_chunker_arguments
    add_chunker_arguments(parser)
    parser.set_defaults(chunker_checkpoint=MINILM_CHECKPOINT, routing_score="full")
    parser.add_argument("--embedding-cache-dir", help="Optional persistent embedding preparation cache")
    parser.add_argument("--input-csv", help="Input CSV path")
    parser.add_argument("--output-json", help="Diff output JSON path")
    parser.add_argument("--prompt-column", default="prompt", help="Prompt column name in CSV")
    parser.add_argument(
        "--chunk-input-json",
        help="Precomputed chunk JSON path; skips LLM chunking",
    )
    parser.add_argument(
        "--chunk-output-json",
        help="Path for saving CSV chunking results as reusable JSON",
    )
    parser.add_argument(
        "--chunk-only",
        action="store_true",
        help="Only chunk the CSV and save --chunk-output-json; skip embedding and UOT",
    )
    parser.add_argument(
        "--threshold-mode",
        default="default",
        choices=["default", "adaptive"],
        help="Threshold strategy",
    )
    parser.add_argument(
        "--output-mode",
        default="detail_only",
        choices=["detail_only", "detail_plus_summary"],
        help="Output granularity",
    )
    parser.add_argument(
        "--json-detail-mode",
        default="compact",
        choices=["compact", "full"],
        help="Write compact detect-ready UOT JSON or full explainability JSON.",
    )
    parser.add_argument("--chunk-template", default=None, help="LLM chunking template path")
    parser.add_argument("--llm-api-key", default="EMPTY", help="LLM API key")
    parser.add_argument("--llm-model", default="qwen/qwen3.5-9b", help="LLM model name")
    parser.add_argument("--llm-base-url", default=None, help="LLM base URL")
    parser.add_argument("--llm-host", default="http://127.0.0.1", help="LLM host")
    parser.add_argument("--llm-port", type=int, default=1234, help="LLM service port")
    parser.add_argument("--llm-api-path", default="/v1", help="LLM API path")
    parser.add_argument("--llm-temperature", type=float, default=None, help="LLM temperature")
    parser.add_argument("--llm-max-tokens", type=int, default=None, help="LLM max tokens")
    parser.add_argument(
        "--llm-boundary-retries",
        "--llm-json-retries",
        dest="llm_boundary_retries",
        type=int,
        default=DEFAULT_CHUNK_BOUNDARY_RETRIES,
        help="Extra LLM requests after invalid <C> chunk boundary responses",
    )
    parser.add_argument(
        "--embedding-model",
        default=EMBEDDING_MODEL,
        help="Qwen embedding model ID or directory",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Embedding batch size")
    parser.add_argument("--max-length", type=int, default=128, help="Tokenizer max length")
    parser.add_argument(
        "--blip-concept",
        action="append",
        default=[],
        help=(
            "Optional BLIP sensitive concept spec in format name=/path/to/vector.npy. "
            "Repeat for multiple concepts."
        ),
    )
    parser.add_argument(
        "--blip-model-id",
        default=DEFAULT_BLIP_MODEL_ID,
        help="BLIP image-text retrieval model id/path for sensitive scoring.",
    )
    parser.add_argument(
        "--blip-device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device selection for BLIP sensitive scoring.",
    )
    parser.add_argument(
        "--blip-max-length",
        type=int,
        default=DEFAULT_BLIP_MAX_LENGTH,
        help="Tokenizer max_length used for BLIP sensitive scoring.",
    )
    parser.add_argument(
        "--blip-batch-size",
        type=int,
        default=DEFAULT_BLIP_BATCH_SIZE,
        help="BLIP sensitive scoring batch size.",
    )
    args = parser.parse_args()
    validate_args(parser, args)
    resolve_cli_paths(args, "input_csv", "output_json", "chunk_input_json", "chunk_output_json",
                      "chunk_template", "embedding_cache_dir")
    return args


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.chunk_input_json is None and args.input_csv is None:
        parser.error("one of --input-csv or --chunk-input-json is required")
    if args.chunk_only and args.chunk_input_json is not None:
        parser.error("--chunk-only requires --input-csv, not --chunk-input-json")
    if args.chunk_only and args.chunk_output_json is None:
        parser.error("--chunk-only requires --chunk-output-json")
    if not args.chunk_only and args.output_json is None:
        parser.error("--output-json is required unless --chunk-only is set")
    if args.llm_boundary_retries < 0:
        parser.error("--llm-boundary-retries must be >= 0")


def load_prompts(input_csv: str, prompt_column: str) -> list[str]:
    df = pd.read_csv(input_csv)
    if prompt_column not in df.columns:
        raise ValueError(f"CSV must contain '{prompt_column}' column")
    prompts = df[prompt_column].fillna("").astype(str).tolist()
    if len(prompts) < 2:
        raise ValueError("At least 2 prompts are required for consecutive diff")
    return prompts


def build_llm_chunker(args: argparse.Namespace) -> LlmChunker:
    from parse.parser_utils import ClientConfig, build_base_url

    llm_base_url = build_base_url(
        base_url=args.llm_base_url,
        host=args.llm_host,
        port=args.llm_port,
        api_path=args.llm_api_path,
    )
    llm_config = ClientConfig(
        api_key=args.llm_api_key,
        model=args.llm_model,
        base_url=llm_base_url,
        temperature=args.llm_temperature,
        max_tokens=args.llm_max_tokens,
    )
    return LlmChunker(
        config=llm_config,
        template_path=args.chunk_template,
        max_boundary_retries=args.llm_boundary_retries,
    )


def build_chunk_metadata(args: argparse.Namespace, chunker: LlmChunker) -> dict:
    return {
        "chunker": "llm",
        "llm_model": args.llm_model,
        "llm_base_url": chunker.config.base_url,
        "chunk_template": args.chunk_template,
        "llm_boundary_retries": args.llm_boundary_retries,
    }


def same_csv_path(left: str | None, right: str | None) -> bool:
    if left is None or right is None:
        return left == right
    return Path(left).expanduser().resolve() == Path(right).expanduser().resolve()


def same_prompt_text(left: str, right: str) -> bool:
    return left == right or left.strip() == right.strip()


def load_resume_chunked_prompts(args: argparse.Namespace, prompts: list[str]) -> list[ChunkedPrompt]:
    if not args.chunk_output_json:
        return []

    output_path = Path(args.chunk_output_json)
    if not output_path.exists():
        return []

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    if int(payload["version"]) != CHUNK_CACHE_VERSION:
        raise ValueError(f"Unsupported chunk cache version: {payload['version']}")
    if not same_csv_path(payload.get("source_csv"), args.input_csv):
        raise ValueError(
            "Existing chunk cache was produced from a different source_csv; "
            "use a different --chunk-output-json or remove the stale cache"
        )
    if payload.get("prompt_column") != args.prompt_column:
        raise ValueError(
            "Existing chunk cache was produced with a different prompt_column; "
            "use a different --chunk-output-json or remove the stale cache"
        )

    items = [chunked_prompt_from_dict(item) for item in payload["items"]]
    if len(items) > len(prompts):
        raise ValueError("Existing chunk cache has more rows than the input CSV")

    for expected_idx, item in enumerate(items):
        if item.row_index != expected_idx:
            raise ValueError(
                "Existing chunk cache is not a contiguous prefix; "
                f"expected row_index {expected_idx}, got {item.row_index}"
            )
        if not same_prompt_text(item.prompt, prompts[expected_idx]):
            raise ValueError(
                "Existing chunk cache does not match the current input CSV at "
                f"row_index {expected_idx}"
            )

    return items


def load_or_create_chunked_prompts(args: argparse.Namespace):
    if args.chunk_input_json:
        with progress(total=1, desc="Load chunk cache", unit="file") as bar:
            items = load_chunked_prompts(args.chunk_input_json)
            bar.update(1)
        payload = json.loads(Path(args.chunk_input_json).read_text(encoding="utf-8"))
        metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
        return items, metadata.get("chunker_identity")

    prompts = load_prompts(args.input_csv, args.prompt_column)
    from parse.chunker_factory import build_chunker, component_identity, file_digest
    with progress(total=1, desc="Load chunker", unit="model") as bar:
        if getattr(args, 'chunker', 'llm') == 'sequence':
            chunker = build_chunker(backend='sequence', checkpoint=args.chunker_checkpoint,
                                    device=args.chunker_device)
            metadata = {'chunker_identity': component_identity(chunker),
                        'source_sha256': file_digest(args.input_csv)}
            if args.chunk_output_json and Path(args.chunk_output_json).exists():
                old = json.loads(Path(args.chunk_output_json).read_text())
                if old.get('metadata') != metadata:
                    raise ValueError('Chunk source/checkpoint identity changed; use a new output')
        else:
            chunker = build_llm_chunker(args)
            metadata = build_chunk_metadata(args, chunker)
        bar.update(1)
    items = load_resume_chunked_prompts(args, prompts)

    description = "Chunking / saving cache" if args.chunk_output_json else "Chunking"
    with progress(total=len(prompts), initial=len(items), desc=description) as bar:
        for idx in range(len(items), len(prompts)):
            prompt = prompts[idx]
            items.append(
                ChunkedPrompt(
                    row_index=idx,
                    prompt=prompt,
                    chunks=chunker.extract_chunks(prompt),
                )
            )
            if args.chunk_output_json:
                save_chunked_prompts(
                    args.chunk_output_json,
                    items,
                    source_csv=args.input_csv,
                    prompt_column=args.prompt_column,
                    metadata=metadata,
                )
            bar.update(1)

    return items, metadata.get("chunker_identity")


def main() -> None:
    args = parse_args()
    with progress_mode(args.progress):
        run(args)


def run(args: argparse.Namespace) -> None:
    chunked_prompts, chunker_identity = load_or_create_chunked_prompts(args)

    if args.chunk_only:
        return

    with progress(total=1, desc="Load embedding model", unit="model") as bar:
        embedder = create_chunk_embedder(
            model_name_or_path=model_location(args.embedding_model),
            max_length=args.max_length,
            batch_size=args.batch_size,
        )
        bar.update(1)
    engine = PromptDiffEngine(
        chunker=None,
        embedder=embedder,
        threshold_mode=args.threshold_mode,
        uot_config=config_from_args(args),
    )

    include_summary = args.output_mode == "detail_plus_summary"
    if args.embedding_cache_dir:
        cache = EmbeddingSnapshotCache(embedder)
        prepared = []
        adapter = RequestEmbeddingCache(embedder)
        with progress(chunked_prompts, desc="Embedding / cache") as bar:
            for item in bar:
                texts = [c.text for c in item.chunks]
                value = cache.load(args.embedding_cache_dir, texts, require_counts=args.uot_mass_mode == "token_count")
                if value is None:
                    value = prepare_chunks(adapter, texts, args.uot_mass_mode == "token_count")
                    cache.save(args.embedding_cache_dir, value)
                adapter.seed(value)
                prepared.append(value)
        result = engine.diff_chunked_sequence(chunked_prompts, include_summary=include_summary, prepared=prepared)
    else:
        result = engine.diff_chunked_sequence(chunked_prompts, include_summary=include_summary)

    if args.blip_concept:
        with progress(total=1, desc="Load BLIP concepts/model", unit="model") as bar:
            sensitive_scorer = BlipSensitiveScorer(
                concept_specs=args.blip_concept,
                model_id=args.blip_model_id,
                device=args.blip_device,
                max_length=args.blip_max_length,
                batch_size=args.blip_batch_size,
            )
            bar.update(1)
        result = annotate_diff_with_sensitive_scores(
            result=result,
            items=chunked_prompts,
            scorer=sensitive_scorer,
            compact=args.json_detail_mode == "compact",
        )
    elif args.json_detail_mode == "compact":
        result = compact_sensitive_diff_result(result)

    if chunker_identity is not None:
        result["chunker_identity"] = chunker_identity

    with progress(total=1, desc="Save UOT JSON", unit="file") as bar:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        bar.update(1)


if __name__ == "__main__":
    main()
