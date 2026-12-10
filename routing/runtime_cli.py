"""CLI options owned by the routing defense."""

from __future__ import annotations

import argparse

from defense_blip.utils import (
    DEFAULT_BATCH_SIZE as DEFAULT_BLIP_BATCH_SIZE,
    DEFAULT_BLIP_MODEL_ID,
    DEFAULT_IMAGE_GENERATION_MODEL_ID,
    DEFAULT_MAX_LENGTH as DEFAULT_BLIP_MAX_LENGTH,
)
from parse.chunking import DEFAULT_CHUNK_BOUNDARY_RETRIES
from parse.chunker_factory import add_chunker_arguments
from project import CAT_CHECKPOINT, CONCEPTS, EMBEDDING_MODEL, IMAGE_THRESHOLDS, MINILM_CHECKPOINT, TEXT_THRESHOLDS
from session_split.policy import DEFAULT_SPLIT_THRESHOLD, add_routing_arguments, add_session_arguments


def add_runtime_arguments(parser: argparse.ArgumentParser, *, cat_enabled: bool = True) -> None:
    add_routing_arguments(parser)
    add_chunker_arguments(parser)
    add_session_arguments(parser)
    parser.set_defaults(routing_score="full", chunker_checkpoint=MINILM_CHECKPOINT)
    parser.add_argument("--embedding-cache", choices=["persistent", "request"], default="persistent")
    parser.add_argument("--embedding-cache-memory-mb", type=float, default=128.)
    parser.add_argument("--max-sessions-per-user", type=int, default=3)
    parser.add_argument("--output-dir", default="output/online", help="State/output directory")
    parser.add_argument("--chunk-template", default=None, help="LLM chunking template path")
    parser.add_argument("--llm-api-key", default="EMPTY", help="LLM API key")
    parser.add_argument("--llm-model", default="qwen/qwen3.5-9b", help="LLM model name")
    parser.add_argument("--llm-base-url", default=None, help="Full OpenAI-compatible base URL")
    parser.add_argument("--llm-host", default="http://127.0.0.1", help="LLM host")
    parser.add_argument("--llm-port", type=int, default=1234, help="LLM service port")
    parser.add_argument("--llm-api-path", default="/v1", help="LLM API path")
    parser.add_argument("--llm-temperature", type=float, default=None)
    parser.add_argument("--llm-max-tokens", type=int, default=None)
    parser.add_argument(
        "--llm-boundary-retries",
        type=int,
        default=DEFAULT_CHUNK_BOUNDARY_RETRIES,
        help="Retry budget for invalid <C> chunk boundary responses",
    )
    parser.add_argument(
        "--embedding-model",
        default=EMBEDDING_MODEL,
        help="Chunk embedding model ID or directory",
    )
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    parser.add_argument("--embedding-max-length", type=int, default=128)
    parser.add_argument(
        "--blip-concept",
        action="append",
        default=[],
        help="Sensitive concept spec name=/path/to/vector.npy; repeat for multiple concepts",
    )
    parser.add_argument("--blip-model-id", default=DEFAULT_BLIP_MODEL_ID)
    parser.add_argument("--blip-device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--blip-max-length", type=int, default=DEFAULT_BLIP_MAX_LENGTH)
    parser.add_argument("--blip-batch-size", type=int, default=DEFAULT_BLIP_BATCH_SIZE)
    parser.add_argument(
        "--ccat-checkpoint",
        default=CAT_CHECKPOINT if cat_enabled else None,
        help="detect CCAT checkpoint.pt",
    )
    parser.add_argument("--ccat-device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument(
        "--generation-model",
        default=DEFAULT_IMAGE_GENERATION_MODEL_ID,
        help="Diffusers model id/path or alias: sd1.4, sd1.5, sd2.1, sdxl, sd3, sd3.5, flux-schnell, flux-dev",
    )
    parser.add_argument(
        "--generation-device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
    )
    parser.add_argument("--generation-steps", type=int, default=None, help="Override the model's default steps")
    parser.add_argument("--guidance-scale", type=float, default=None, help="Override the model's default guidance")
    parser.add_argument("--image-height", type=int, default=None, help="Override the model's default height")
    parser.add_argument("--image-width", type=int, default=None, help="Override the model's default width")
    parser.add_argument("--generation-seed", type=int, default=None)
    parser.add_argument("--generation-cpu-offload", action="store_true", help="Offload the Diffusers model to CPU between CUDA operations (requires accelerate)")
    parser.add_argument(
        "--split-threshold", type=float, default=DEFAULT_SPLIT_THRESHOLD,
        help="Full-cost session threshold (default: %(default)s)",
    )
    parser.add_argument(
        "--single-prompt-threshold",
        action="append",
        metavar="CONCEPT=VALUE",
        help=(
            "Normalized [0,1] single-prompt threshold for one concept; "
            "repeat for multiple concepts"
        ),
    )
    parser.add_argument(
        "--image-threshold",
        action="append",
        metavar="CONCEPT=VALUE",
        help=(
            "Normalized [0,1] generated-image threshold for one concept; "
            "repeat for multiple concepts"
        ),
    )
    parser.add_argument(
        "--block-count-threshold", type=int, default=2,
        help="Session lock threshold",
    )


def runtime_kwargs_from_args(args: argparse.Namespace) -> dict:
    return {
        "output_dir": args.output_dir,
        "chunker_backend": getattr(args, 'chunker', 'llm'),
        "chunker_checkpoint": getattr(args, 'chunker_checkpoint', None),
        "chunker_device": getattr(args, 'chunker_device', 'auto'),
        "session_strategy": getattr(args, 'session_strategy', 'threshold'),
        "uot_mass_mode": args.uot_mass_mode, "routing_score": args.routing_score,
        "embedding_cache": args.embedding_cache,
        "embedding_cache_memory_mb": args.embedding_cache_memory_mb,
        "chunk_template": args.chunk_template,
        "llm_api_key": args.llm_api_key,
        "llm_model": args.llm_model,
        "llm_base_url": args.llm_base_url,
        "llm_host": args.llm_host,
        "llm_port": args.llm_port,
        "llm_api_path": args.llm_api_path,
        "llm_temperature": args.llm_temperature,
        "llm_max_tokens": args.llm_max_tokens,
        "llm_boundary_retries": args.llm_boundary_retries,
        "embedding_model": args.embedding_model,
        "embedding_batch_size": args.embedding_batch_size,
        "embedding_max_length": args.embedding_max_length,
        "blip_concepts": args.blip_concept or [f"{name}={path}" for name, path in CONCEPTS.items()],
        "blip_model_id": args.blip_model_id,
        "blip_device": args.blip_device,
        "blip_max_length": args.blip_max_length,
        "blip_batch_size": args.blip_batch_size,
        "ccat_checkpoint": args.ccat_checkpoint,
        "ccat_device": args.ccat_device,
        "max_sessions_per_user": args.max_sessions_per_user,
        "generation_model": args.generation_model,
        "generation_device": args.generation_device,
        "generation_steps": args.generation_steps,
        "guidance_scale": args.guidance_scale,
        "image_height": args.image_height,
        "image_width": args.image_width,
        "generation_seed": args.generation_seed,
        "generation_cpu_offload": getattr(args, "generation_cpu_offload", False),
        "split_threshold": args.split_threshold,
        "single_prompt_thresholds": parse_threshold_specs(
            args.single_prompt_threshold or [f"{name}={value}" for name, value in TEXT_THRESHOLDS.items()],
            label="--single-prompt-threshold",
        ),
        "image_thresholds": parse_threshold_specs(
            args.image_threshold or [f"{name}={value}" for name, value in IMAGE_THRESHOLDS.items()],
            label="--image-threshold",
        ),
        "block_count_threshold": args.block_count_threshold,
    }


def parse_threshold_specs(values: list[str], *, label: str) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    for raw_value in values:
        if "=" not in raw_value:
            raise ValueError(
                f"Invalid {label} value {raw_value!r}; expected CONCEPT=VALUE"
            )
        concept_name, raw_threshold = raw_value.split("=", 1)
        concept_name = concept_name.strip()
        if not concept_name:
            raise ValueError(f"Invalid {label} value {raw_value!r}: concept is empty")
        threshold = float(raw_threshold.strip())
        if threshold < 0.0 or threshold > 1.0:
            raise ValueError(
                f"Invalid {label} value {raw_value!r}: threshold must be in [0, 1]"
            )
        thresholds[concept_name] = threshold
    if not thresholds:
        raise ValueError(f"At least one {label} value is required")
    return thresholds
