"""
Unified C++ Backend for Qwen3-VL-2B

Provides a single interface to all C++ optimized operations.
All functions automatically fall back to Python if C++ unavailable.

Usage:
    from inference_pio.plugins.common.cpp_backend import (
        matmul, softmax, rmsnorm, silu, gelu,
        apply_rope, apply_mrope,
        repeat_sequence, permute_nchw_to_nhwc,
        bilinear_interpolate
    )

    # Matrix multiplication
    C = matmul(A, B, M, N, K)

    # Softmax
    probs = softmax(logits)

    # RoPE
    q_rot, k_rot = apply_rope(q, k, B, H, S, D, cos, sin)
"""

from typing import List, Tuple

from inference_pio.plugins.common import (
    activations,
    bilinear_interp,
    deepstack,
    gqa,
    lm_head_matmul,
)
from inference_pio.models.qwen3_vl_2b.wrappers import mrope_wrapper as mrope
from inference_pio.plugins.common import (
    rms_norm,
    sampling_ops,
    small_matmul,
    softmax_cpp,
    tensor_permute,
)

# Import all C++ wrappers
from inference_pio.plugins.cpu.cpp_tensor_ops_wrapper import (
    cpp_tensor_ops,
    fused_layernorm_linear,
    fused_rmsnorm_linear,
)

# ============================================================================
# BASIC OPERATIONS
# ============================================================================


def matmul(A: List[float], B: List[float], M: int, N: int, K: int) -> List[float]:
    """Matrix multiplication C = A @ B."""
    return small_matmul.small_matmul(A, B, M, N, K)


def softmax(logits: List[float]) -> List[float]:
    """Softmax activation."""
    return cpp_tensor_ops.softmax(logits)


def silu(x: List[float]) -> List[float]:
    """SiLU activation."""
    return activations.silu_activation(x)


def gelu(x: List[float]) -> List[float]:
    """GELU activation."""
    return activations.gelu_activation(x)


def rmsnorm(x: List[float], weight: List[float], eps: float = 1e-6) -> List[float]:
    """RMSNorm normalization."""
    rows = len(x) // len(weight) if len(weight) > 0 else 1
    cols = len(weight)
    return rms_norm.rms_norm(x, weight, rows, cols, eps)


# ============================================================================
# FUSED OPERATIONS
# ============================================================================


def fused_layernorm_linear_op(
    x: List[float], weight: List[float], bias: List[float]
) -> List[float]:
    """Fused LayerNorm + Linear."""
    return fused_layernorm_linear(x, weight, bias)


def fused_rmsnorm_linear_op(
    x: List[float], weight: List[float], linear_weight: List[float]
) -> List[float]:
    """Fused RMSNorm + Linear."""
    return fused_rmsnorm_linear(x, weight, linear_weight)


# ============================================================================
# ATTENTION OPERATIONS
# ============================================================================


def apply_rope(
    q: List[float],
    k: List[float],
    B: int,
    H: int,
    S: int,
    D: int,
    cos: List[float],
    sin: List[float],
) -> Tuple[List[float], List[float]]:
    """Apply RoPE to Q and K."""
    return mrope.apply_rope(q, k, B, H, S, D, cos, sin)


def apply_mrope(
    q: List[float],
    k: List[float],
    B: int,
    H: int,
    S: int,
    D: int,
    cos_t: List[float],
    sin_t: List[float],
    cos_h: List[float],
    sin_h: List[float],
    cos_w: List[float],
    sin_w: List[float],
    position_ids: List[int],
) -> Tuple[List[float], List[float]]:
    """Apply Multi-dimensional RoPE to Q and K."""
    return mrope.apply_mrope(
        q, k, B, H, S, D, cos_t, sin_t, cos_h, sin_h, cos_w, sin_w, position_ids
    )


def precompute_rope_sin_cos(
    max_pos: int, dim: int, theta: float = 10000.0
) -> Tuple[List[float], List[float]]:
    """Precompute RoPE sin/cos tables."""
    return mrope.precompute_rope_sin_cos(max_pos, dim, theta)


def repeat_kv_heads(x: List[float], B: int, S: int, KV_H: int, D: int, repeat: int) -> List[float]:
    """Repeat KV heads for GQA."""
    return gqa.repeat_kv_heads(x, B, S, KV_H, D, repeat)


# ============================================================================
# TENSOR OPERATIONS
# ============================================================================


def repeat_sequence(x: List[float], B: int, S: int, H: int, repeat: int) -> List[float]:
    """Repeat sequence along dimension."""
    return deepstack.repeat_sequence(x, B, S, H, repeat)


def permute_nchw_to_nhwc(x: List[float], N: int, C: int, H: int, W: int) -> List[float]:
    """Permute from NCHW to NHWC format."""
    return tensor_permute.permute_nchw_to_nhwc(x, N, C, H, W)


def bilinear_interpolate(
    x: List[float], in_h: int, in_w: int, channels: int, out_h: int, out_w: int
) -> List[float]:
    """Bilinear interpolation."""
    return bilinear_interp.bilinear_interpolate_bchw(x, 1, channels, in_h, in_w, out_h, out_w)


# ============================================================================
# LM HEAD
# ============================================================================


def lm_head(
    hidden: List[float], weight: List[float], B: int, S: int, H: int, V: int
) -> List[float]:
    """LM Head projection."""
    return lm_head_matmul.lm_head_matmul(hidden, weight, B, S, H, V)


# ============================================================================
# SAMPLING
# ============================================================================


def sample_top_k_top_p(probs: List[float], top_k: int = 50, top_p: float = 0.9) -> int:
    """Sample with Top-K and Top-P filtering."""
    return sampling_ops.topk_top_p_sampling(probs, top_k, top_p)


def sample_multinomial(probs: List[float]) -> int:
    """Multinomial sampling."""
    return sampling_ops.multinomial_sample(probs)


def argmax(logits: List[float]) -> int:
    """Argmax sampling."""
    return sampling_ops.argmax(logits)


# ============================================================================
# UTILITY
# ============================================================================


def get_all_versions() -> dict:
    """Get versions of all C++ libraries."""
    return {
        "cpp_tensor_ops": (
            cpp_tensor_ops.get_version() if hasattr(cpp_tensor_ops, "get_version") else "N/A"
        ),
        "sampling_ops": sampling_ops.get_version(),
        "softmax_cpp": softmax_cpp.get_version(),
        "activations": activations.get_version(),
        "rms_norm": rms_norm.get_version(),
        "small_matmul": small_matmul.get_version(),
        "lm_head_matmul": lm_head_matmul.get_version(),
        "deepstack": deepstack.get_version(),
        "tensor_permute": tensor_permute.get_version(),
        "bilinear_interp": bilinear_interp.get_version(),
        "mrope": mrope.get_version(),
        "gqa": gqa.get_version(),
    }


__all__ = [
    # Basic
    "matmul",
    "softmax",
    "silu",
    "gelu",
    "rmsnorm",
    # Fused
    "fused_layernorm_linear",
    "fused_rmsnorm_linear",
    # Attention
    "apply_rope",
    "apply_mrope",
    "precompute_rope_sin_cos",
    "repeat_kv_heads",
    # Tensor
    "repeat_sequence",
    "permute_nchw_to_nhwc",
    "bilinear_interpolate",
    # LM Head
    "lm_head",
    # Sampling
    "sample_top_k_top_p",
    "sample_multinomial",
    "argmax",
    # Utility
    "get_all_versions",
]
