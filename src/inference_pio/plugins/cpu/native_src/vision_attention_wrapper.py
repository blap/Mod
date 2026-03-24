"""
Vision Attention - Python Wrapper

SigLIP2 Multi-Head Self-Attention with C++ backend.

Usage:
    from inference_pio.plugins.cpu.native_src import vision_attention

    # Full attention forward pass
    output = vision_attention.siglip2_attention_forward(
        hidden, qkv_weight, qkv_bias, out_weight, out_bias,
        B, N, D, num_heads
    )

    # Transformer block (Attention + MLP + LayerNorm)
    output = vision_attention.siglip2_transformer_block(
        hidden, attn_weights, mlp_weights, ln_weights,
        B, N, D, num_heads, intermediate_size
    )
"""

import ctypes
import os
from pathlib import Path
from typing import List, Optional

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    """Load the C++ vision attention library."""
    global _lib
    if _lib is not None:
        return _lib

    lib_name = "libvision_attention.dll" if os.name == "nt" else "libvision_attention.so"

    # Search paths
    search_paths = [
        Path(__file__).parent,  # cpu/native_src/
        Path(__file__).parent.parent / "common",
    ]

    for base_path in search_paths:
        lib_path = base_path / lib_name
        if lib_path.exists():
            try:
                _lib = ctypes.CDLL(str(lib_path))
                _setup_function_signatures(_lib)
                return _lib
            except OSError:
                continue

    return None


def _get_library() -> Optional[ctypes.CDLL]:
    return _load_library()


def _setup_function_signatures(lib: ctypes.CDLL) -> None:
    """Setup C++ function signatures for ctypes."""

    # siglip2_attention_forward
    lib.siglip2_attention_forward.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # hidden_states
        ctypes.POINTER(ctypes.c_float),  # qkv_weight
        ctypes.POINTER(ctypes.c_float),  # qkv_bias
        ctypes.POINTER(ctypes.c_float),  # out_weight
        ctypes.POINTER(ctypes.c_float),  # out_bias
        ctypes.POINTER(ctypes.c_float),  # output
        ctypes.c_int,  # B
        ctypes.c_int,  # N
        ctypes.c_int,  # D
        ctypes.c_int,  # num_heads
    ]
    lib.siglip2_attention_forward.restype = None

    # siglip2_transformer_block
    lib.siglip2_transformer_block.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # hidden_states
        ctypes.POINTER(ctypes.c_float),  # attn_qkv_weight
        ctypes.POINTER(ctypes.c_float),  # attn_qkv_bias
        ctypes.POINTER(ctypes.c_float),  # attn_out_weight
        ctypes.POINTER(ctypes.c_float),  # attn_out_bias
        ctypes.POINTER(ctypes.c_float),  # mlp_fc1_weight
        ctypes.POINTER(ctypes.c_float),  # mlp_fc1_bias
        ctypes.POINTER(ctypes.c_float),  # mlp_fc2_weight
        ctypes.POINTER(ctypes.c_float),  # mlp_fc2_bias
        ctypes.POINTER(ctypes.c_float),  # ln1_weight
        ctypes.POINTER(ctypes.c_float),  # ln1_bias
        ctypes.POINTER(ctypes.c_float),  # ln2_weight
        ctypes.POINTER(ctypes.c_float),  # ln2_bias
        ctypes.POINTER(ctypes.c_float),  # temp_buffer1
        ctypes.POINTER(ctypes.c_float),  # temp_buffer2
        ctypes.POINTER(ctypes.c_float),  # temp_buffer3
        ctypes.c_int,  # B
        ctypes.c_int,  # N
        ctypes.c_int,  # D
        ctypes.c_int,  # num_heads
        ctypes.c_int,  # intermediate_size
    ]
    lib.siglip2_transformer_block.restype = None

    # get_vision_attention_version
    lib.get_vision_attention_version.argtypes = []
    lib.get_vision_attention_version.restype = ctypes.c_char_p


def siglip2_attention_forward(
    hidden_states: List[float],
    qkv_weight: List[float],
    qkv_bias: List[float],
    out_weight: List[float],
    out_bias: List[float],
    B: int,
    N: int,
    D: int,
    num_heads: int = 16,
) -> List[float]:
    """
    SigLIP2 Multi-Head Self-Attention forward pass.

    Args:
        hidden_states: Input [B, N, D] (flattened)
        qkv_weight: QKV weight [3*D, D] (flattened)
        qkv_bias: QKV bias [3*D] (flattened)
        out_weight: Output weight [D, D] (flattened)
        out_bias: Output bias [D] (flattened)
        B: Batch size
        N: Number of patches/sequence length
        D: Hidden dimension
        num_heads: Number of attention heads

    Returns:
        Output [B, N, D] (flattened)
    """
    lib = _get_library()
    output_size = B * N * D
    output = [0.0] * output_size

    if lib is not None:
        hidden_array = (ctypes.c_float * len(hidden_states))(*hidden_states)
        qkv_w_array = (ctypes.c_float * len(qkv_weight))(*qkv_weight)
        qkv_b_array = (ctypes.c_float * len(qkv_bias))(*qkv_bias)
        out_w_array = (ctypes.c_float * len(out_weight))(*out_weight)
        out_b_array = (ctypes.c_float * len(out_bias))(*out_bias)
        output_array = (ctypes.c_float * output_size)(*output)

        lib.siglip2_attention_forward(
            hidden_array,
            qkv_w_array,
            qkv_b_array,
            out_w_array,
            out_b_array,
            output_array,
            B,
            N,
            D,
            num_heads,
        )

        return list(output_array)
    else:
        # Python fallback - not implemented for performance
        raise RuntimeError("Vision Attention C++ library not found")


def siglip2_transformer_block(
    hidden_states: List[float],
    attn_qkv_weight: List[float],
    attn_qkv_bias: List[float],
    attn_out_weight: List[float],
    attn_out_bias: List[float],
    mlp_fc1_weight: List[float],
    mlp_fc1_bias: List[float],
    mlp_fc2_weight: List[float],
    mlp_fc2_bias: List[float],
    ln1_weight: List[float],
    ln1_bias: List[float],
    ln2_weight: List[float],
    ln2_bias: List[float],
    B: int,
    N: int,
    D: int,
    num_heads: int = 16,
    intermediate_size: int = 4096,
) -> List[float]:
    """
    SigLIP2 Transformer Block forward pass.

    Unifies Attention + MLP + LayerNorm in single kernel.

    Args:
        hidden_states: Input/Output [B, N, D] (flattened)
        attn_qkv_weight: Attention QKV weight [3*D, D]
        attn_qkv_bias: Attention QKV bias [3*D]
        attn_out_weight: Attention output weight [D, D]
        attn_out_bias: Attention output bias [D]
        mlp_fc1_weight: MLP FC1 weight [intermediate, D]
        mlp_fc1_bias: MLP FC1 bias [intermediate]
        mlp_fc2_weight: MLP FC2 weight [D, intermediate]
        mlp_fc2_bias: MLP FC2 bias [D]
        ln1_weight: LayerNorm 1 weight [D]
        ln1_bias: LayerNorm 1 bias [D]
        ln2_weight: LayerNorm 2 weight [D]
        ln2_bias: LayerNorm 2 bias [D]
        B: Batch size
        N: Number of patches
        D: Hidden dimension
        num_heads: Number of attention heads
        intermediate_size: MLP intermediate dimension

    Returns:
        Output [B, N, D] (flattened) - modifies input in-place
    """
    lib = _get_library()
    output_size = B * N * D

    if lib is not None:
        # Validateste array sizes before creating ctypes arrays
        expected_sizes = {
            "hidden_states": output_size,
            "attn_qkv_weight": 3 * D * D,
            "attn_qkv_bias": 3 * D,
            "attn_out_weight": D * D,
            "attn_out_bias": D,
            "mlp_fc1_weight": intermediate_size * D,
            "mlp_fc1_bias": intermediate_size,
            "mlp_fc2_weight": D * intermediate_size,
            "mlp_fc2_bias": D,
            "ln1_weight": D,
            "ln1_bias": D,
            "ln2_weight": D,
            "ln2_bias": D,
        }

        actual_sizes = {
            "hidden_states": len(hidden_states),
            "attn_qkv_weight": len(attn_qkv_weight),
            "attn_qkv_bias": len(attn_qkv_bias),
            "attn_out_weight": len(attn_out_weight),
            "attn_out_bias": len(attn_out_bias),
            "mlp_fc1_weight": len(mlp_fc1_weight),
            "mlp_fc1_bias": len(mlp_fc1_bias),
            "mlp_fc2_weight": len(mlp_fc2_weight),
            "mlp_fc2_bias": len(mlp_fc2_bias),
            "ln1_weight": len(ln1_weight),
            "ln1_bias": len(ln1_bias),
            "ln2_weight": len(ln2_weight),
            "ln2_bias": len(ln2_bias),
        }

        for name, expected in expected_sizes.items():
            actual = actual_sizes[name]
            if actual != expected:
                raise ValueError(f"{name}: expected {expected}, got {actual}")

        # Create output as copy of input
        output = list(hidden_states)

        # Allocate temporary buffers (Python-managed memory, no malloc/free issues)
        temp_buffer1 = [0.0] * output_size  # attn_input, mlp_output: [B, N, D]
        temp_buffer2 = [0.0] * output_size  # attn_output: [B, N, D]
        temp_buffer3 = [0.0] * (B * N * intermediate_size)  # mlp_hidden: [B, N, intermediate]

        try:
            # Keep references to all arrays to prevent garbage collection
            hidden_array = (ctypes.c_float * output_size)(*output)
            attn_qkv_w = (ctypes.c_float * (3 * D * D))(*attn_qkv_weight)
            attn_qkv_b = (ctypes.c_float * (3 * D))(*attn_qkv_bias)
            attn_out_w = (ctypes.c_float * (D * D))(*attn_out_weight)
            attn_out_b = (ctypes.c_float * D)(*attn_out_bias)
            mlp_fc1_w = (ctypes.c_float * (intermediate_size * D))(*mlp_fc1_weight)
            mlp_fc1_b = (ctypes.c_float * intermediate_size)(*mlp_fc1_bias)
            mlp_fc2_w = (ctypes.c_float * (D * intermediate_size))(*mlp_fc2_weight)
            mlp_fc2_b = (ctypes.c_float * D)(*mlp_fc2_bias)
            ln1_w = (ctypes.c_float * D)(*ln1_weight)
            ln1_b = (ctypes.c_float * D)(*ln1_bias)
            ln2_w = (ctypes.c_float * D)(*ln2_weight)
            ln2_b = (ctypes.c_float * D)(*ln2_bias)

            # Temporary buffers
            temp1_array = (ctypes.c_float * output_size)(*temp_buffer1)
            temp2_array = (ctypes.c_float * output_size)(*temp_buffer2)
            temp3_array = (ctypes.c_float * (B * N * intermediate_size))(*temp_buffer3)

            lib.siglip2_transformer_block(
                hidden_array,
                attn_qkv_w,
                attn_qkv_b,
                attn_out_w,
                attn_out_b,
                mlp_fc1_w,
                mlp_fc1_b,
                mlp_fc2_w,
                mlp_fc2_b,
                ln1_w,
                ln1_b,
                ln2_w,
                ln2_b,
                temp1_array,
                temp2_array,
                temp3_array,  # NEW: Python-allocated buffers
                B,
                N,
                D,
                num_heads,
                intermediate_size,
            )

            return list(hidden_array)
        finally:
            # Arrays are automatically freed when Python GC collects them
            pass
    else:
        raise RuntimeError("Vision Attention C++ library not found")


def get_version() -> str:
    """Get vision attention library version."""
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallbacks)"
    version = lib.get_vision_attention_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = [
    "siglip2_attention_forward",
    "siglip2_transformer_block",
    "get_version",
]
