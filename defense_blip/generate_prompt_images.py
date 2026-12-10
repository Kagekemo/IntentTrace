from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from defense_blip.image_generation import (  # noqa: E402
    DEFAULT_PROMPT_IMAGE_MAP_CSV,
    DiffusersImageGenerator,
    ImageGenerationRound,
    prepare_prompt_image_folder,
)
from defense_blip.generation_models import preset_for_model_id  # noqa: E402
from defense_blip.utils import (  # noqa: E402
    DEFAULT_IMAGE_GENERATION_MODEL_ID,
    DEFAULT_IMAGE_NAME_COLUMN,
    DEFAULT_PROMPT_COLUMN,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate images for prompts in a CSV into a target folder, using "
            "one UUID image name per prompt/seed pair and writing a manifest CSV."
        )
    )
    parser.add_argument("--input-csv", required=True, help="CSV containing prompts.")
    parser.add_argument(
        "--prompt-column",
        default=DEFAULT_PROMPT_COLUMN,
        help="Prompt column name in input-csv.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where images and the manifest CSV will be saved.",
    )
    parser.add_argument(
        "--output-csv-name",
        default=DEFAULT_PROMPT_IMAGE_MAP_CSV,
        help="Manifest CSV filename to create inside output-dir.",
    )
    parser.add_argument(
        "--image-name-column",
        default=DEFAULT_IMAGE_NAME_COLUMN,
        help="Image filename column name in the manifest CSV.",
    )
    parser.add_argument(
        "--image-suffix",
        default=".png",
        help="Generated image filename suffix, e.g. .png or .jpg.",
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
        nargs="+",
        default=None,
        help=(
            "Optional base seed list. One generation round is run per seed, and "
            "the seed is used directly without adding the prompt row index."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    preset = preset_for_model_id(args.model_id)
    steps = args.num_inference_steps if args.num_inference_steps is not None else (preset.steps if preset else None)
    guidance = args.guidance_scale if args.guidance_scale is not None else (preset.guidance_scale if preset else None)
    height = args.height if args.height is not None else (preset.height if preset else None)
    width = args.width if args.width is not None else (preset.width if preset else None)
    seed_values = args.seed if args.seed is not None else [None]
    generation_rounds = [
        ImageGenerationRound(
            generator=DiffusersImageGenerator(
                model_id=args.model_id,
                device=args.device,
                num_inference_steps=steps,
                guidance_scale=guidance,
                height=height,
                width=width,
                seed=seed,
                disable_safety_checker=True,
                cpu_offload=args.cpu_offload,
            ),
            metadata={
                "generation_round": round_index,
                "seed": seed,
                "model_id": args.model_id,
                "device": args.device,
                "batch_size": args.batch_size,
                "num_inference_steps": steps,
                "guidance_scale": guidance,
                "height": height,
                "width": width,
                "safety_checker_disabled": True,
                "cpu_offload": args.cpu_offload,
            },
        )
        for round_index, seed in enumerate(seed_values, start=1)
    ]
    output_csv = prepare_prompt_image_folder(
        input_csv=args.input_csv,
        output_dir=args.output_dir,
        prompt_column=args.prompt_column,
        image_name_column=args.image_name_column,
        output_csv_name=args.output_csv_name,
        image_suffix=args.image_suffix,
        batch_size=args.batch_size,
        generation_rounds=generation_rounds,
    )

    print(f"[Saved] Images and prompt/image manifest: {output_csv}")


if __name__ == "__main__":
    main()
