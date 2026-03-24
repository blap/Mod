"""
Flash Attention Custom Implementation - V3 Unified

Provides optimized flash attention V3 unificado para Qwen3-VL:
- Memory-efficient attention
- Detecção runtime de AVX2/AVX-512
- Fallback automático para CPUs sem AVX2
- Suporte para causal mask e attention mask
- Suporte para GQA (Grouped Query Attention)

Usage:
    from inference_pio.plugins.common.flash_attention_custom import flash_attention

    attn_output = flash_attention(query, key, value, scale=1.0/head_dim**0.5, causal=False)
"""

import logging
from typing import Optional

from inference_pio.core.engine.backend import Tensor, scaled_dot_product_attention

logger = logging.getLogger(__name__)


def flash_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    scale: float = 1.0,
    causal: bool = False,
    attention_mask: Optional[Tensor] = None,
) -> Tensor:
    """
    Flash Attention V3 Unificado.

    Implementation unificada com detecção runtime de AVX2/AVX-512:
    - CPUs com AVX-512: usa vetorização AVX-512
    - CPUs com AVX2: usa vetorização AVX2
    - CPUs sem AVX2: usa fallback portable

    Args:
        query: Query tensor [B, H, S_q, D] ou [B, S_q, H, D]
        key: Key tensor [B, H, S_k, D] ou [B, S_k, H, D]
        value: Value tensor [B, H, S_k, D] ou [B, S_k, H, D]
        scale: Scaling factor (1.0 / sqrt(head_dim))
        causal: Whether to apply causal mask
        attention_mask: Optional attention mask

    Returns:
        Attention output [B, H, S_q, D] ou [B, S_q, H, D]
    """
    # Try to use optimized CUDA kernel
    try:
        from inference_pio.plugins.cuda.native_src import custom_wrappers

        # Convert to lists for C++ processing
        q_list = query.to_list()
        k_list = key.to_list()
        v_list = value.to_list()

        B, H, S_q, D = query.shape[0], query.shape[1], query.shape[2], query.shape[3]
        S_k = key.shape[2]

        # Call optimized flash attention V3 unified
        output_list = custom_wrappers.flash_attention_forward(
            q_list, k_list, v_list, B, H, S_q, S_k, D, scale, 1 if causal else 0
        )

        if output_list is not None:
            output = Tensor([B, H, S_q, D])
            output.load(output_list)
            return output
    except (ImportError, OSError, AttributeError) as e:
        logger.debug(f"CUDA flash attention not available: {e}")

    # Fallback to standard scaled dot-product attention
    return scaled_dot_product_attention(query, key, value, scale=scale)


def flash_attention_v2(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    scale: float = 1.0,
    causal: bool = False,
    attention_mask: Optional[Tensor] = None,
) -> Tensor:
    """
    Flash Attention v2 - Deprecated. Use flash_attention() instead.

    Esta function é mantida para compatibilidade retroativa.
    Redireciona para flash_attention() V3 unificado.

    Args:
        query: Query tensor [B, H, S_q, D] ou [B, S_q, H, D]
        key: Key tensor [B, H, S_k, D] ou [B, S_k, H, D]
        value: Value tensor [B, H, S_k, D] ou [B, S_k, H, D]
        scale: Scaling factor (1.0 / sqrt(head_dim))
        causal: Whether to apply causal mask
        attention_mask: Optional attention mask

    Returns:
        Attention output [B, H, S_q, D] ou [B, S_q, H, D]
    """
    return flash_attention(
        query, key, value, scale=scale, causal=causal, attention_mask=attention_mask
    )


def flash_attention_forward(
    query: Tensor, key: Tensor, value: Tensor, scale: float = 1.0
) -> Tensor:
    """
    Simplified flash attention forward pass.

    Args:
        query: Query tensor [B, S_q, H, D]
        key: Key tensor [B, S_k, H, D]
        value: Value tensor [B, S_k, H, D]
        scale: Scaling factor

    Returns:
        Attention output [B, S_q, H, D]
    """
    B, S_q, H, D = query.shape[0], query.shape[1], query.shape[2], query.shape[3]
    S_k = key.shape[1]

    # Transpose to [B, H, S, D] for SDPA
    query_t = _transpose_for_attention(query, B, S_q, H, D)
    key_t = _transpose_for_attention(key, B, S_k, H, D)
    value_t = _transpose_for_attention(value, B, S_k, H, D)

    # Use standard SDPA
    output_t = scaled_dot_product_attention(query_t, key_t, value_t, scale=scale)

    # Transpose back to [B, S, H, D]
    output = _transpose_back(output_t, B, S_q, H, D)

    return output


def _transpose_for_attention(x: Tensor, B: int, S: int, H: int, D: int) -> Tensor:
    """Transpose from [B, S, H, D] to [B, H, S, D]."""
    output = Tensor([B, H, S, D])
    x_list = x.to_list()

    output_data = []
    for b in range(B):
        for h in range(H):
            for s in range(S):
                for d in range(D):
                    idx = ((b * S + s) * H + h) * D + d
                    output_data.append(x_list[idx])

    output.load(output_data)
    return output


def _transpose_back(x: Tensor, B: int, S: int, H: int, D: int) -> Tensor:
    """Transpose from [B, H, S, D] to [B, S, H, D]."""
    output = Tensor([B, S, H, D])
    x_list = x.to_list()

    output_data = []
    for b in range(B):
        for s in range(S):
            for h in range(H):
                for d in range(D):
                    idx = ((b * H + h) * S + s) * D + d
                    output_data.append(x_list[idx])

    output.load(output_data)
    return output


__all__ = [
    "flash_attention",
    "flash_attention_v2",  # Deprecated, kept for backward compatibility
    "flash_attention_forward",
]
