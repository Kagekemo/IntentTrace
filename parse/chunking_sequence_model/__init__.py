"""Teacher-supervised, end-to-end semantic boundary students."""

from .types import Chunk, ChunkedPrompt

__all__ = ["Chunk", "ChunkedPrompt", "SequenceSemanticChunker"]


def __getattr__(name):
    if name == "SequenceSemanticChunker":
        from .model import SequenceSemanticChunker
        return SequenceSemanticChunker
    raise AttributeError(name)
