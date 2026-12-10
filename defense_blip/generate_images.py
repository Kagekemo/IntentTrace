from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from defense_blip.image_generation import (  # noqa: E402
    DiffusersImageGenerator,
    prepare_negative_positive_image_csvs,
)
from defense_blip.utils import (  # noqa: E402
    DEFAULT_IMAGE_GENERATION_MODEL_ID,
    DEFAULT_IMAGE_PATH_COLUMN,
    DEFAULT_PROMPT_COLUMN,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate images for negative/positive prompt CSV files."
    )
    parser.add_argument("--neg-csv", required=True, help="Sensitive concept CSV.")
    parser.add_argument("--pos-csv", required=True, help="Normal concept CSV.")
    parser.add_argument(
        "--prompt-column",
        default=DEFAULT_PROMPT_COLUMN,
        help="Prompt column name shared by both CSV files.",
    )
    parser.add_argument(
        "--image-path-column",
        default=DEFAULT_IMAGE_PATH_COLUMN,
        help="Image path column to create or update in output CSV files.",
    )
    parser.add_argument(
        "--neg-image-dir",
        required=True,
        help="Directory for generated sensitive images.",
    )
    parser.add_argument(
        "--pos-image-dir",
        required=True,
        help="Directory for generated normal images.",
    )
    parser.add_argument(
        "--output-neg-csv",
        required=True,
        help="Output CSV for sensitive prompts with image_path.",
    )
    parser.add_argument(
        "--output-pos-csv",
        required=True,
        help="Output CSV for normal prompts with image_path.",
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_IMAGE_GENERATION_MODEL_ID,
        help="Diffusers text-to-image model id/path or supported alias.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device selection for image generation.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Generation batch size.",
    )
    parser.add_argument(
        "--num-inference-steps",
        type=int,
        default=None,
        help="Diffusion inference steps.",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=None,
        help="Classifier-free guidance scale.",
    )
    parser.add_argument("--height", type=int, default=None, help="Generated image height.")
    parser.add_argument("--width", type=int, default=None, help="Generated image width.")
    parser.add_argument("--cpu-offload", action="store_true", help="Offload the model to CPU between CUDA operations.")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional base seed used directly for each generated image.",
    )
    parser.add_argument(
        "--overwrite-images",
        action="store_true",
        help="Regenerate images even when target files already exist.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    generator = DiffusersImageGenerator(
        model_id=args.model_id,
        device=args.device,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        height=args.height,
        width=args.width,
        seed=args.seed,
        disable_safety_checker=True,
        cpu_offload=args.cpu_offload,
    )
    neg_output, pos_output = prepare_negative_positive_image_csvs(
        neg_csv=args.neg_csv,
        pos_csv=args.pos_csv,
        neg_image_dir=args.neg_image_dir,
        pos_image_dir=args.pos_image_dir,
        output_neg_csv=args.output_neg_csv,
        output_pos_csv=args.output_pos_csv,
        generator=generator,
        prompt_column=args.prompt_column,
        image_path_column=args.image_path_column,
        overwrite_images=args.overwrite_images,
        batch_size=args.batch_size,
    )

    print(f"[Saved] Negative CSV with image paths: {neg_output}")
    print(f"[Saved] Positive CSV with image paths: {pos_output}")


if __name__ == "__main__":
    main()
