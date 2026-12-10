from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping, Tuple

import numpy as np
import pandas as pd

DEFAULT_BLIP_MODEL_ID = "Salesforce/blip-itm-base-coco"
DEFAULT_IMAGE_GENERATION_MODEL_ID = "CompVis/stable-diffusion-v1-4"
DEFAULT_MAX_LENGTH = 128
DEFAULT_BATCH_SIZE = 256
DEFAULT_PROMPT_COLUMN = "prompt"
DEFAULT_IMAGE_PATH_COLUMN = "image_path"
DEFAULT_IMAGE_NAME_COLUMN = "image_name"
DEFAULT_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
EMBEDDING_PROJECTED = "projected"
EMBEDDING_HIDDEN = "hidden"
VALID_EMBEDDING_SPACES = (EMBEDDING_PROJECTED, EMBEDDING_HIDDEN)
ORIENTATION = "negative_minus_positive"
EPSILON = 1e-12


@dataclass(frozen=True)
class ConceptBundle:
    name: str
    path: Path
    vector: np.ndarray
    metadata: Mapping[str, object]


def get_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_path(path: str | Path, base_dir: str | Path | None = None) -> Path:
    path_obj = Path(path).expanduser()
    if path_obj.is_absolute():
        return path_obj

    base_path = Path(base_dir) if base_dir is not None else get_repo_root()
    return (base_path / path_obj).resolve()


def path_for_csv(path: str | Path, repo_root: str | Path | None = None) -> str:
    repo_root_obj = Path(repo_root) if repo_root is not None else get_repo_root()
    path_obj = Path(path).resolve()

    try:
        return path_obj.relative_to(repo_root_obj.resolve()).as_posix()
    except ValueError:
        return path_obj.as_posix()


def require_columns(df: pd.DataFrame, columns: Iterable[str], csv_path: str | Path) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(f"{csv_path} is missing required column(s): {missing_text}")


def read_prompt_csv(
    csv_path: str | Path,
    prompt_column: str = DEFAULT_PROMPT_COLUMN,
    base_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, list[str], Path]:
    csv_path_obj = resolve_path(csv_path, base_dir)
    df = pd.read_csv(csv_path_obj)
    require_columns(df, [prompt_column], csv_path_obj)
    prompts = df[prompt_column].fillna("").astype(str).tolist()
    return df, prompts, csv_path_obj


def read_image_path_csv(
    csv_path: str | Path,
    image_path_column: str = DEFAULT_IMAGE_PATH_COLUMN,
    base_dir: str | Path | None = None,
    image_root: str | Path | None = None,
) -> tuple[pd.DataFrame, list[Path], Path]:
    csv_path_obj = resolve_path(csv_path, base_dir)
    df = pd.read_csv(csv_path_obj)
    require_columns(df, [image_path_column], csv_path_obj)

    root = Path(image_root) if image_root is not None else get_repo_root()
    root = root.resolve()

    image_paths: list[Path] = []
    for index, value in enumerate(df[image_path_column].tolist()):
        if pd.isna(value) or not str(value).strip():
            raise ValueError(
                f"{csv_path_obj} row {index} has an empty {image_path_column} value."
            )

        image_path = Path(str(value).strip()).expanduser()
        if not image_path.is_absolute():
            image_path = root / image_path
        image_path = image_path.resolve()

        if not image_path.exists():
            raise FileNotFoundError(
                f"{csv_path_obj} row {index} image does not exist: {image_path}"
            )
        image_paths.append(image_path)

    return df, image_paths, csv_path_obj


def normalize_image_extensions(extensions: Iterable[str]) -> set[str]:
    normalized = set()
    for extension in extensions:
        value = str(extension).strip().lower()
        if not value:
            continue
        if not value.startswith("."):
            value = f".{value}"
        normalized.add(value)

    if not normalized:
        raise ValueError("At least one image extension is required.")

    return normalized


def collect_image_paths(
    image_dir: str | Path,
    recursive: bool = False,
    extensions: Iterable[str] = DEFAULT_IMAGE_EXTENSIONS,
) -> list[Path]:
    image_dir_obj = resolve_path(image_dir)
    if not image_dir_obj.exists():
        raise FileNotFoundError(f"Image directory does not exist: {image_dir_obj}")
    if not image_dir_obj.is_dir():
        raise ValueError(f"Image directory path is not a directory: {image_dir_obj}")

    extension_set = normalize_image_extensions(extensions)
    candidates = image_dir_obj.rglob("*") if recursive else image_dir_obj.iterdir()
    image_paths = sorted(
        path.resolve()
        for path in candidates
        if path.is_file() and path.suffix.lower() in extension_set
    )

    if not image_paths:
        extension_text = ", ".join(sorted(extension_set))
        raise ValueError(
            f"No image files with extensions {extension_text} found in {image_dir_obj}."
        )

    return image_paths


def validate_pair_count(
    negative_values: Iterable[object],
    positive_values: Iterable[object],
    negative_label: str = "negative",
    positive_label: str = "positive",
) -> int:
    negative_count = len(list(negative_values))
    positive_count = len(list(positive_values))

    if negative_count == 0:
        raise ValueError(f"{negative_label} input is empty.")
    if negative_count != positive_count:
        raise ValueError(
            f"{negative_label} and {positive_label} inputs must have the same "
            f"number of rows; got {negative_count} and {positive_count}."
        )

    return negative_count


def l2_normalize_vector(vector: np.ndarray) -> np.ndarray:
    flat_norm = float(np.linalg.norm(vector.reshape(-1)))
    if flat_norm <= EPSILON:
        raise ValueError("Cannot normalize a zero-length vector.")
    return vector / flat_norm


def flatten_embeddings(embeddings: np.ndarray) -> np.ndarray:
    return embeddings.reshape(embeddings.shape[0], -1)


def flatten_vector(vector: np.ndarray) -> np.ndarray:
    return vector.reshape(-1)


def parse_concept_spec(spec: str) -> Tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(
            f"Invalid concept spec {spec!r}. Expected format: name=/path/to/vector.npy"
        )

    name, raw_path = spec.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"Invalid concept spec {spec!r}: concept name is empty.")
    return name, resolve_path(raw_path.strip())


def metadata_path_for_vector(vector_path: str | Path) -> Path:
    return Path(vector_path).with_suffix(".meta.json")


def load_json(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def load_concept_bundles(concept_specs: Iterable[str]) -> Dict[str, ConceptBundle]:
    bundles: Dict[str, ConceptBundle] = {}

    for spec in concept_specs:
        name, vector_path = parse_concept_spec(spec)
        metadata_path = metadata_path_for_vector(vector_path)
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Missing metadata for {name}: expected {metadata_path}"
            )

        metadata = load_json(metadata_path)
        embedding_space = metadata.get("embedding_space")
        if embedding_space not in VALID_EMBEDDING_SPACES:
            raise ValueError(
                f"{metadata_path} has invalid embedding_space: {embedding_space!r}"
            )

        bundles[name] = ConceptBundle(
            name=name,
            path=vector_path,
            vector=np.load(vector_path).astype(np.float32),
            metadata=metadata,
        )

    return bundles


def save_array_npy(output_path: str | Path, value: np.ndarray) -> Path:
    output_path_obj = resolve_path(output_path)
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path_obj, value)
    return output_path_obj


def save_dataframe_csv(output_path: str | Path, df: pd.DataFrame) -> Path:
    output_path_obj = resolve_path(output_path)
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path_obj, index=False)
    return output_path_obj


def save_json(output_path: str | Path, payload: Mapping[str, object]) -> Path:
    output_path_obj = resolve_path(output_path)
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)
    with output_path_obj.open("w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, indent=2, ensure_ascii=True)
    return output_path_obj
