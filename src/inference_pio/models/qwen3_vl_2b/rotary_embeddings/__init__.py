"""
Rotary Embeddings for Qwen3-VL-2B

Implements Interleaved MRoPE (Multimodal Rotary Position Embedding)
for handling text, image, and video inputs with balanced frequency
allocation across temporal, horizontal, and vertical dimensions.
"""

from .interleaved_mrope import (
    InterleavedMRoPE,
    Qwen3VLRotaryEmbedding,
    create_interleaved_mrope,
    create_qwen3_vl_rotary_embedding,
)

__all__ = [
    "InterleavedMRoPE",
    "Qwen3VLRotaryEmbedding",
    "create_interleaved_mrope",
    "create_qwen3_vl_rotary_embedding",
]
