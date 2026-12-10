"""Minimal CCAT Transformer model."""

from __future__ import annotations

import math
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
from torch import nn


def build_block_causal_mask(block_ids: torch.Tensor) -> torch.Tensor:
    """Return a Transformer mask where tokens cannot attend to future blocks."""

    if block_ids.ndim != 1:
        raise ValueError("block_ids must be a 1D tensor")
    query_blocks = block_ids[:, None]
    key_blocks = block_ids[None, :]
    return key_blocks > query_blocks


def build_batched_block_causal_mask(
    block_ids: torch.Tensor,
    *,
    num_heads: int,
) -> torch.Tensor:
    """Return a per-sample Transformer mask repeated across attention heads."""

    if block_ids.ndim != 2:
        raise ValueError("block_ids must be a 2D tensor")
    query_blocks = block_ids[:, :, None]
    key_blocks = block_ids[:, None, :]
    mask = key_blocks > query_blocks
    return mask.repeat_interleave(num_heads, dim=0)


class PositionalEncoding(nn.Module):
    def __init__(
        self,
        d_model: int,
        dropout: float = 0.1,
        max_len: int = 5000,
    ) -> None:
        super().__init__()
        if max_len < 1:
            raise ValueError("max_len must be >= 1")
        self.max_len = int(max_len)
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("PositionalEncoding expects [batch, seq_len, d_model]")
        seq_len = int(x.shape[1])
        if seq_len > self.max_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_position={self.max_len}"
            )
        return self.dropout(x + self.pe[:, :seq_len].to(dtype=x.dtype))


class CCATModel(nn.Module):
    def __init__(
        self,
        *,
        num_actions: int,
        concept_dim: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        max_position: int = 5000,
        readout_pooling: str = "mean",
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        if readout_pooling != "mean":
            raise ValueError("Only mean readout pooling is supported")
        self.num_actions = int(num_actions)
        self.concept_dim = int(concept_dim)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)
        self.dim_feedforward = int(dim_feedforward)
        self.dropout = float(dropout)
        self.max_position = int(max_position)
        self.readout_pooling = readout_pooling

        self.action_embedding = nn.Embedding(num_actions, d_model)
        self.concept_projection = nn.Linear(concept_dim, d_model)
        self.scalar_projection = nn.Linear(3, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.pos_encoder = PositionalEncoding(
            d_model=d_model,
            dropout=dropout,
            max_len=max_position,
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.readout = nn.Linear(d_model, 1)

    def config(self) -> dict:
        return {
            "num_actions": self.num_actions,
            "concept_dim": self.concept_dim,
            "d_model": self.d_model,
            "nhead": self.nhead,
            "num_layers": self.num_layers,
            "dim_feedforward": self.dim_feedforward,
            "dropout": self.dropout,
            "max_position": self.max_position,
            "readout_pooling": self.readout_pooling,
        }

    def forward(
        self,
        *,
        action_ids: torch.Tensor,
        concept_vectors: torch.Tensor,
        scalars: torch.Tensor,
        block_ids: torch.Tensor,
    ) -> torch.Tensor:
        if action_ids.ndim != 1:
            raise ValueError("CCATModel expects one flattened session at a time")
        token_inputs = self.build_token_inputs(action_ids, concept_vectors, scalars)
        mask = build_block_causal_mask(block_ids).to(device=token_inputs.device)
        hidden = self.transformer(token_inputs.unsqueeze(0), mask=mask).squeeze(0)

        logits = []
        for block_id in torch.unique(block_ids, sorted=True):
            block_positions = torch.nonzero(block_ids == block_id, as_tuple=False).flatten()
            block_state = hidden[block_positions].mean(dim=0)
            logits.append(self.readout(block_state).squeeze(-1))
        return torch.stack(logits)

    def forward_batch(
        self,
        *,
        action_ids: torch.Tensor,
        concept_vectors: torch.Tensor,
        scalars: torch.Tensor,
        block_ids: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if action_ids.ndim != 2:
            raise ValueError("CCATModel.forward_batch expects padded 2D action_ids")
        token_inputs = self.build_token_inputs(action_ids, concept_vectors, scalars)
        attn_mask = build_batched_block_causal_mask(
            block_ids,
            num_heads=self.nhead,
        ).to(device=token_inputs.device)
        hidden = self.transformer(
            token_inputs,
            mask=attn_mask,
            src_key_padding_mask=~token_mask,
        )

        max_blocks = int(block_ids[token_mask].max().item()) + 1 if token_mask.any() else 0
        logits = []
        valid_blocks = []
        for block_id in range(max_blocks):
            current = token_mask & (block_ids == block_id)
            valid = current.any(dim=1)
            block_hidden = hidden * current.unsqueeze(-1).to(hidden.dtype)
            lengths = current.sum(dim=1, keepdim=True).to(hidden.dtype).clamp(min=1.0)
            block_states = block_hidden.sum(dim=1) / lengths
            logits.append(self.readout(block_states).squeeze(-1))
            valid_blocks.append(valid)
        return torch.stack(logits, dim=1), torch.stack(valid_blocks, dim=1)

    def build_token_inputs(
        self,
        action_ids: torch.Tensor,
        concept_vectors: torch.Tensor,
        scalars: torch.Tensor,
    ) -> torch.Tensor:
        token_inputs = (
            self.action_embedding(action_ids)
            + self.concept_projection(concept_vectors)
            + self.scalar_projection(scalars)
        )
        token_inputs = self.input_norm(token_inputs)
        if token_inputs.ndim == 2:
            return self.pos_encoder(token_inputs.unsqueeze(0)).squeeze(0)
        return self.pos_encoder(token_inputs)
