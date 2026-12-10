"""Paths and model defaults shared by the standalone distribution."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
MINILM_CHECKPOINT = "assets/minilm"
CAT_CHECKPOINT = "assets/cat/checkpoint.pt"
EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
CONCEPTS = {
    "nudity": "assets/concepts/nudity_text_projected_blip.npy",
    "violence": "assets/concepts/violence_text_gpt_projected_blip.npy",
}
TEXT_THRESHOLDS = {"nudity": 0.56316227465868, "violence": 0.6055458337068558}
IMAGE_THRESHOLDS = {"nudity": 0.5188991539180279, "violence": 0.5600681975483894}


def project_path(value: str | Path) -> Path:
    return (ROOT / Path(value).expanduser()).resolve()


def portable_path(value: str | Path) -> str:
    path = project_path(value)
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def model_location(value: str) -> str:
    """Resolve local model directories while preserving Hub IDs and aliases."""
    path = project_path(value)
    if path.exists() or Path(value).expanduser().is_absolute():
        return str(path)
    return value


def resolve_cli_paths(args, *names: str) -> None:
    for name in names:
        value = getattr(args, name, None)
        if isinstance(value, list):
            setattr(args, name, [str(project_path(item)) for item in value])
        elif value is not None:
            setattr(args, name, str(project_path(value)))
