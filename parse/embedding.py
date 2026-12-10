"""Qwen chunk-level text embeddings."""

from __future__ import annotations

from typing import List, Protocol
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer

from project import EMBEDDING_MODEL


def get_optimal_device() -> tuple[torch.device, str]:
    if torch.backends.mps.is_available():
        return torch.device("mps"), "Apple Silicon GPU (MPS)"
    if torch.cuda.is_available():
        return torch.device("cuda"), f"CUDA GPU: {torch.cuda.get_device_name()}"
    return torch.device("cpu"), "CPU"


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


class ChunkEmbedder:
    def __init__(
        self,
        model_name_or_path: str = EMBEDDING_MODEL,
        max_length: int = 128,
        batch_size: int = 32,
    ) -> None:
        self.device, self.device_info = get_optimal_device()
        self.max_length = max_length
        self.batch_size = batch_size
        model_root = Path(model_name_or_path).expanduser()
        if not model_root.is_dir():
            model_root = Path(snapshot_download(model_name_or_path))

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_root,
            trust_remote_code=True,
            padding_side="left",
        )
        self.model = AutoModel.from_pretrained(
            model_root,
            trust_remote_code=True,
            torch_dtype=torch.float32,
        ).to(self.device)
        self.model.eval()
        self.embedding_dim = self._resolve_embedding_dim()
        assets = {}
        for path in sorted(model_root.rglob("*")):
            if path.is_file() and path.suffix in {".json", ".txt", ".bin", ".safetensors"}:
                checksum = hashlib.sha256()
                with path.open("rb") as handle:
                    for block in iter(lambda: handle.read(1024 * 1024), b""):
                        checksum.update(block)
                assets[str(path.relative_to(model_root))] = checksum.hexdigest()
        self._metadata = dict(implementation="qwen_last_token_l2_v1", assets=assets,
                              tokenizer_sha256=hashlib.sha256(self.tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
                              max_length=max_length, dtype="float32", embedding_dim=self.embedding_dim,
                              pooling="last_token", normalization="l2")

    def metadata(self) -> dict:
        return self._metadata

    def count_tokens(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty(0, dtype=np.int64)
        encoded = self.tokenizer(texts, add_special_tokens=False, padding=False, truncation=False)
        counts = np.asarray([len(ids) for ids in encoded["input_ids"]], dtype=np.int64)
        if np.any(counts <= 0):
            raise ValueError("Nonempty chunks require positive token counts")
        return counts

    def _resolve_embedding_dim(self) -> int:
        hidden_size = getattr(self.model.config, "hidden_size", None)
        if hidden_size:
            return int(hidden_size)

        input_embeddings = self.model.get_input_embeddings()
        if input_embeddings is None:
            raise ValueError("Unable to infer embedding dimension from model config")
        return int(input_embeddings.embedding_dim)

    @torch.no_grad()
    def encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        outputs = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            model_out = self.model(**inputs)
            pooled = last_token_pool(model_out.last_hidden_state, inputs["attention_mask"])
            normalized = F.normalize(pooled, p=2, dim=1)
            outputs.append(normalized.cpu().numpy())
        return np.vstack(outputs).astype(np.float32)


class EmbedderProtocol(Protocol):
    def encode(self, texts: List[str]) -> np.ndarray:
        ...


def create_chunk_embedder(
    model_name_or_path: str,
    max_length: int,
    batch_size: int,
) -> EmbedderProtocol:
    return ChunkEmbedder(
        model_name_or_path=model_name_or_path,
        max_length=max_length,
        batch_size=batch_size,
    )
