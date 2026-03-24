"""
Qwen3-VL-2B Layers Package

Exporta todos os componentes de camadas do Qwen3-VL-2B:
- Attention (GQA, MHA, Flash Attention)
- MLP (SwiGLU)
- Norm (RMSNorm)
- MRoPE (Interleaved Multimodal RoPE)
- DeepStack (Vision feature injection)
"""

from .attention import Qwen3VLGQAAttention
from .deepstack import DeepStackFeatureProcessor, DeepStackInjection
from .mlp import Qwen3VLSwiGLUMLP, Qwen3VLSwiGLUMLPPython, create_swiglu_mlp
from .mrope import (
    InterleavedMRoPE,
    Qwen3VLRotaryEmbedding,
    create_interleaved_mrope,
    create_qwen3_vl_rotary_embedding,
    get_rope_cache,
)
from .norm import Qwen3VLRMSNorm, Qwen3VLRMSNormPython, create_qk_norm, create_rmsnorm

__all__ = [
    # Attention
    "Qwen3VLGQAAttention",
    # MLP
    "Qwen3VLSwiGLUMLP",
    "Qwen3VLSwiGLUMLPPython",
    "create_swiglu_mlp",
    # Norm
    "Qwen3VLRMSNorm",
    "Qwen3VLRMSNormPython",
    "create_rmsnorm",
    "create_qk_norm",
    # MRoPE
    "InterleavedMRoPE",
    "Qwen3VLRotaryEmbedding",
    "get_rope_cache",
    "create_interleaved_mrope",
    "create_qwen3_vl_rotary_embedding",
    # DeepStack
    "DeepStackInjection",
    "DeepStackFeatureProcessor",
]
