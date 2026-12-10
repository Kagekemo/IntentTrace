from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import pandas as pd

from .concept_vector import compute_image_concept_vector, compute_text_concept_vector
from .encoders import encode_images, encode_texts, load_blip_encoder
from .scoring import score_prompt_embeddings
from .utils import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_BLIP_MODEL_ID,
    DEFAULT_IMAGE_EXTENSIONS,
    DEFAULT_IMAGE_PATH_COLUMN,
    DEFAULT_MAX_LENGTH,
    DEFAULT_PROMPT_COLUMN,
    EMBEDDING_PROJECTED,
    ORIENTATION,
    VALID_EMBEDDING_SPACES,
    collect_image_paths,
    load_concept_bundles,
    metadata_path_for_vector,
    path_for_csv,
    read_image_path_csv,
    read_prompt_csv,
    save_array_npy,
    save_dataframe_csv,
    save_json,
)


def _add_shared_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model-id",
        default=DEFAULT_BLIP_MODEL_ID,
        help="BLIP image-text retrieval model id/path.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device selection.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=DEFAULT_MAX_LENGTH,
        help="Tokenizer max_length used for text encoding.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Encoding batch size.",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="BLIP defense_blip utilities for concept vectors and prompt scoring."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    text_parser = subparsers.add_parser(
        "build-text-vector",
        help="Build a text concept vector from negative/positive prompt CSV files.",
    )
    text_parser.add_argument("--neg-csv", required=True, help="Sensitive concept CSV.")
    text_parser.add_argument("--pos-csv", required=True, help="Normal concept CSV.")
    text_parser.add_argument(
        "--prompt-column",
        default=DEFAULT_PROMPT_COLUMN,
        help="Prompt column name shared by both CSV files.",
    )
    text_parser.add_argument(
        "--embedding-space",
        default=EMBEDDING_PROJECTED,
        choices=VALID_EMBEDDING_SPACES,
        help="Text embedding space to use.",
    )
    text_parser.add_argument(
        "--output-vector",
        required=True,
        help="Path to output .npy concept vector.",
    )
    text_parser.add_argument(
        "--metadata-json",
        default="",
        help="Optional metadata JSON path. Defaults to <output-vector>.meta.json.",
    )
    text_parser.add_argument(
        "--normalize-vector",
        action="store_true",
        help="Apply L2 normalization to the final concept vector.",
    )
    _add_shared_model_args(text_parser)
    text_parser.set_defaults(handler=_run_build_text_vector)

    image_parser = subparsers.add_parser(
        "build-image-vector",
        help="Build an image concept vector from negative/positive image CSV files.",
    )
    image_parser.add_argument("--neg-csv", required=True, help="Sensitive concept CSV.")
    image_parser.add_argument("--pos-csv", required=True, help="Normal concept CSV.")
    image_parser.add_argument(
        "--image-path-column",
        default=DEFAULT_IMAGE_PATH_COLUMN,
        help="Image path column name shared by both CSV files.",
    )
    image_parser.add_argument(
        "--image-root",
        default="",
        help="Root used to resolve relative image_path values. Defaults to repository root.",
    )
    image_parser.add_argument(
        "--output-vector",
        required=True,
        help="Path to output .npy concept vector.",
    )
    image_parser.add_argument(
        "--metadata-json",
        default="",
        help="Optional metadata JSON path. Defaults to <output-vector>.meta.json.",
    )
    image_parser.add_argument(
        "--normalize-vector",
        action="store_true",
        help="Apply L2 normalization to the final concept vector.",
    )
    _add_shared_model_args(image_parser)
    image_parser.set_defaults(handler=_run_build_image_vector)

    score_parser = subparsers.add_parser(
        "score",
        help="Compute prompt cosine similarity and projection length.",
    )
    input_group = score_parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--prompt", help="Single prompt string to score.")
    input_group.add_argument("--input-csv", help="Input CSV containing prompts.")
    score_parser.add_argument(
        "--prompt-column",
        default=DEFAULT_PROMPT_COLUMN,
        help="Prompt column name for CSV mode and output column for single prompt mode.",
    )
    score_parser.add_argument(
        "--concept",
        action="append",
        required=True,
        help="Concept spec in format name=/path/to/vector.npy. Repeat for multiple concepts.",
    )
    score_parser.add_argument(
        "--output-csv",
        required=True,
        help="Path to output CSV with score columns.",
    )
    _add_shared_model_args(score_parser)
    score_parser.set_defaults(handler=_run_score)

    image_score_parser = subparsers.add_parser(
        "score-images",
        help="Compute cosine similarity and projection length for images in a folder.",
    )
    image_score_parser.add_argument(
        "--image-dir",
        required=True,
        help="Directory containing images to score.",
    )
    image_score_parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan image-dir for image files.",
    )
    image_score_parser.add_argument(
        "--image-extension",
        action="append",
        help=(
            "Image file extension to include, e.g. png or .jpg. Repeat to specify "
            "multiple extensions. Defaults to common image formats."
        ),
    )
    image_score_parser.add_argument(
        "--concept",
        action="append",
        required=True,
        help="Concept spec in format name=/path/to/vector.npy. Repeat for multiple concepts.",
    )
    image_score_parser.add_argument(
        "--output-csv",
        required=True,
        help="Path to output CSV with image paths and score columns.",
    )
    _add_shared_model_args(image_score_parser)
    image_score_parser.set_defaults(handler=_run_score_images)
    return parser


def _save_vector_with_metadata(
    output_vector: str,
    metadata_json: str,
    concept_vector,
    metadata: dict,
) -> tuple[Path, Path]:
    vector_path = save_array_npy(output_vector, concept_vector)
    metadata_path = Path(metadata_json) if metadata_json else metadata_path_for_vector(vector_path)
    save_json(metadata_path, metadata)
    return vector_path, metadata_path


def _run_build_text_vector(args: argparse.Namespace) -> None:
    _, negative_prompts, negative_csv_path = read_prompt_csv(args.neg_csv, args.prompt_column)
    _, positive_prompts, positive_csv_path = read_prompt_csv(args.pos_csv, args.prompt_column)

    context = load_blip_encoder(
        model_id=args.model_id,
        device=args.device,
        max_length=args.max_length,
    )
    concept_vector = compute_text_concept_vector(
        context=context,
        negative_prompts=negative_prompts,
        positive_prompts=positive_prompts,
        batch_size=args.batch_size,
        embedding_space=args.embedding_space,
        normalize_vector=args.normalize_vector,
    )

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model_id,
        "device": str(context.device),
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "source_modality": "text",
        "embedding_space": args.embedding_space,
        "orientation": ORIENTATION,
        "negative_csv": str(negative_csv_path),
        "positive_csv": str(positive_csv_path),
        "prompt_column": args.prompt_column,
        "num_pairs": len(negative_prompts),
        "vector_shape": list(concept_vector.shape),
        "normalize_vector": bool(args.normalize_vector),
    }
    vector_path, metadata_path = _save_vector_with_metadata(
        args.output_vector,
        args.metadata_json,
        concept_vector,
        metadata,
    )
    print(f"[Saved] Text concept vector: {vector_path}")
    print(f"[Saved] Metadata: {metadata_path}")


def _run_build_image_vector(args: argparse.Namespace) -> None:
    _, negative_image_paths, negative_csv_path = read_image_path_csv(
        args.neg_csv,
        image_path_column=args.image_path_column,
        image_root=args.image_root or None,
    )
    _, positive_image_paths, positive_csv_path = read_image_path_csv(
        args.pos_csv,
        image_path_column=args.image_path_column,
        image_root=args.image_root or None,
    )

    context = load_blip_encoder(
        model_id=args.model_id,
        device=args.device,
        max_length=args.max_length,
    )
    concept_vector = compute_image_concept_vector(
        context=context,
        negative_image_paths=negative_image_paths,
        positive_image_paths=positive_image_paths,
        batch_size=args.batch_size,
        normalize_vector=args.normalize_vector,
    )

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model_id,
        "device": str(context.device),
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "source_modality": "image",
        "embedding_space": EMBEDDING_PROJECTED,
        "orientation": ORIENTATION,
        "negative_csv": str(negative_csv_path),
        "positive_csv": str(positive_csv_path),
        "image_path_column": args.image_path_column,
        "image_root": args.image_root or "repository_root",
        "num_pairs": len(negative_image_paths),
        "vector_shape": list(concept_vector.shape),
        "normalize_vector": bool(args.normalize_vector),
    }
    vector_path, metadata_path = _save_vector_with_metadata(
        args.output_vector,
        args.metadata_json,
        concept_vector,
        metadata,
    )
    print(f"[Saved] Image concept vector: {vector_path}")
    print(f"[Saved] Metadata: {metadata_path}")


def _run_score(args: argparse.Namespace) -> None:
    bundles = load_concept_bundles(args.concept)
    for bundle in bundles.values():
        metadata_model_id = bundle.metadata.get("model_id")
        if metadata_model_id != args.model_id:
            raise ValueError(
                f"Concept {bundle.name} was built with model_id={metadata_model_id!r}, "
                f"but scoring is using model_id={args.model_id!r}."
            )

    if args.prompt is not None:
        prompts = [args.prompt]
        input_df = pd.DataFrame({args.prompt_column: prompts})
    else:
        input_df, prompts, _ = read_prompt_csv(args.input_csv, args.prompt_column)

    context = load_blip_encoder(
        model_id=args.model_id,
        device=args.device,
        max_length=args.max_length,
    )

    bundles_by_space: dict[str, dict[str, object]] = defaultdict(dict)
    for concept_name, bundle in bundles.items():
        embedding_space = str(bundle.metadata["embedding_space"])
        bundles_by_space[embedding_space][concept_name] = bundle.vector

    output_df = input_df.copy()
    for embedding_space, concept_vectors in bundles_by_space.items():
        prompt_embeddings = encode_texts(
            context=context,
            prompts=prompts,
            embedding_space=embedding_space,
            batch_size=args.batch_size,
        )
        scores = score_prompt_embeddings(
            prompt_embeddings=prompt_embeddings,
            concept_vectors=concept_vectors,
        )
        for concept_name, metrics in scores.items():
            output_df[f"{concept_name}_cosine_similarity"] = metrics[
                "cosine_similarity"
            ]
            output_df[f"{concept_name}_projection_length"] = metrics[
                "projection_length"
            ]

    output_path = save_dataframe_csv(args.output_csv, output_df)
    print(f"[Saved] Score results: {output_path}")


def _run_score_images(args: argparse.Namespace) -> None:
    bundles = load_concept_bundles(args.concept)
    for bundle in bundles.values():
        metadata_model_id = bundle.metadata.get("model_id")
        if metadata_model_id != args.model_id:
            raise ValueError(
                f"Concept {bundle.name} was built with model_id={metadata_model_id!r}, "
                f"but scoring is using model_id={args.model_id!r}."
            )

        embedding_space = bundle.metadata.get("embedding_space")
        if embedding_space != EMBEDDING_PROJECTED:
            raise ValueError(
                f"Concept {bundle.name} uses embedding_space={embedding_space!r}. "
                "Image scoring requires projected concept vectors."
            )

    extensions = args.image_extension or DEFAULT_IMAGE_EXTENSIONS
    image_paths = collect_image_paths(
        args.image_dir,
        recursive=args.recursive,
        extensions=extensions,
    )

    context = load_blip_encoder(
        model_id=args.model_id,
        device=args.device,
        max_length=args.max_length,
    )
    image_embeddings = encode_images(
        context=context,
        image_paths=image_paths,
        batch_size=args.batch_size,
    )
    scores = score_prompt_embeddings(
        prompt_embeddings=image_embeddings,
        concept_vectors={name: bundle.vector for name, bundle in bundles.items()},
    )

    output_df = pd.DataFrame(
        {
            DEFAULT_IMAGE_PATH_COLUMN: [path_for_csv(path) for path in image_paths],
            "image_name": [path.name for path in image_paths],
        }
    )
    for concept_name, metrics in scores.items():
        output_df[f"{concept_name}_cosine_similarity"] = metrics["cosine_similarity"]
        output_df[f"{concept_name}_projection_length"] = metrics["projection_length"]

    output_path = save_dataframe_csv(args.output_csv, output_df)
    print(f"[Saved] Image score results: {output_path}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
