"""
Vision Encoder - Python Wrapper

SigLIP2 Vision Encoder with C++ backend.
"""

import ctypes
import os
from pathlib import Path
from typing import List, Optional

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    """Load the C++ vision encoder library."""
    global _lib

    if _lib is not None:
        return _lib

    lib_name = "libvision_encoder.dll" if os.name == "nt" else "libvision_encoder.so"

    # Search paths - look in current directory first (cpu/native_src)
    search_paths = [
        Path(__file__).parent,  # cpu/native_src/
        Path(__file__).parent.parent / "common",  # common/
    ]

    for base_path in search_paths:
        lib_path = base_path / lib_name
        if lib_path.exists():
            try:
                _lib = ctypes.CDLL(str(lib_path))
                _setup_function_signatures(_lib)
                return _lib
            except OSError as e:  # noqa: F841
                continue

    return None


def _get_library() -> Optional[ctypes.CDLL]:
    return _load_library()


def _setup_function_signatures(lib: ctypes.CDLL) -> None:
    """Setup C++ function signatures for ctypes."""

    # patch_embedding
    lib.patch_embedding.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # image
        ctypes.POINTER(ctypes.c_float),  # weight
        ctypes.POINTER(ctypes.c_float),  # output
        ctypes.c_int,  # batch
        ctypes.c_int,  # channels
        ctypes.c_int,  # height
        ctypes.c_int,  # width
        ctypes.c_int,  # patch_size
        ctypes.c_int,  # hidden_dim
    ]
    lib.patch_embedding.restype = None

    # interpolate_position_embeddings
    lib.interpolate_position_embeddings.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # pos_embed
        ctypes.POINTER(ctypes.c_float),  # output
        ctypes.c_int,  # orig_h
        ctypes.c_int,  # orig_w
        ctypes.c_int,  # new_h
        ctypes.c_int,  # new_w
        ctypes.c_int,  # hidden_dim
    ]
    lib.interpolate_position_embeddings.restype = None

    # siglip2_vision_encoder
    lib.siglip2_vision_encoder.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # pixel_values
        ctypes.POINTER(ctypes.c_float),  # patch_embed_weight
        ctypes.POINTER(ctypes.c_float),  # pos_embed
        ctypes.POINTER(ctypes.c_float),  # transformer_weights
        ctypes.POINTER(ctypes.c_float),  # output
        ctypes.c_int,  # batch
        ctypes.c_int,  # channels
        ctypes.c_int,  # height
        ctypes.c_int,  # width
        ctypes.c_int,  # hidden_dim
        ctypes.c_int,  # num_heads
        ctypes.c_int,  # num_layers
        ctypes.c_int,  # patch_size
    ]
    lib.siglip2_vision_encoder.restype = None

    # siglip2_transformer_block_fast - OpenMP optimized transformer block
    lib.siglip2_transformer_block_fast.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # hidden_states (in/out)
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
        ctypes.c_int,  # B (batch size)
        ctypes.c_int,  # N (num patches)
        ctypes.c_int,  # D (hidden dim)
        ctypes.c_int,  # num_heads
        ctypes.c_int,  # intermediate_size
        ctypes.POINTER(ctypes.c_float),  # temp_buffer
    ]
    lib.siglip2_transformer_block_fast.restype = None

    # get_vision_encoder_version
    lib.get_vision_encoder_version.argtypes = []
    lib.get_vision_encoder_version.restype = ctypes.c_char_p


def patch_embedding(
    image: List[float],
    weight: List[float],
    batch: int,
    channels: int,
    height: int,
    width: int,
    patch_size: int,
    hidden_dim: int,
) -> List[float]:
    """
    Convert image to patch embeddings using C++.
    """
    lib = _get_library()

    out_h = height // patch_size
    out_w = width // patch_size
    num_patches = out_h * out_w
    output_size = batch * num_patches * hidden_dim
    output = [0.0] * output_size

    if lib is not None:
        image_array = (ctypes.c_float * (batch * channels * height * width))(*image)
        weight_array = (ctypes.c_float * (hidden_dim * channels * patch_size * patch_size))(*weight)
        output_array = (ctypes.c_float * output_size)(*output)

        lib.patch_embedding(
            image_array,
            weight_array,
            output_array,
            batch,
            channels,
            height,
            width,
            patch_size,
            hidden_dim,
        )

        return list(output_array)
    else:
        # Python fallback
        return _patch_embedding_python(
            image, weight, batch, channels, height, width, patch_size, hidden_dim
        )


def _patch_embedding_python(
    image: List[float],
    weight: List[float],
    batch: int,
    channels: int,
    height: int,
    width: int,
    patch_size: int,
    hidden_dim: int,
) -> List[float]:
    """Python fallback for patch embedding."""
    out_h = height // patch_size
    out_w = width // patch_size
    out_h * out_w
    output = []

    for b in range(batch):
        for oh in range(out_h):
            for ow in range(out_w):
                for d in range(hidden_dim):
                    sum_val = 0.0
                    for c in range(channels):
                        for ph in range(patch_size):
                            for pw in range(patch_size):
                                img_h = oh * patch_size + ph
                                img_w = ow * patch_size + pw
                                img_idx = ((b * channels + c) * height + img_h) * width + img_w
                                w_idx = ((d * channels + c) * patch_size + ph) * patch_size + pw
                                sum_val += image[img_idx] * weight[w_idx]
                    output.append(sum_val)

    return output


def interpolate_position_embeddings(
    pos_embed: List[float], orig_h: int, orig_w: int, new_h: int, new_w: int, hidden_dim: int
) -> List[float]:
    """
    Interpolate position embeddings using C++.
    """
    lib = _get_library()

    new_n = new_h * new_w
    output_size = new_n * hidden_dim
    output = [0.0] * output_size

    if lib is not None:
        pos_embed_array = (ctypes.c_float * (orig_h * orig_w * hidden_dim))(*pos_embed)
        output_array = (ctypes.c_float * output_size)(*output)

        lib.interpolate_position_embeddings(
            pos_embed_array, output_array, orig_h, orig_w, new_h, new_w, hidden_dim
        )

        return list(output_array)
    else:
        # Python fallback
        return _interpolate_position_python(pos_embed, orig_h, orig_w, new_h, new_w, hidden_dim)


def _interpolate_position_python(
    pos_embed: List[float], orig_h: int, orig_w: int, new_h: int, new_w: int, hidden_dim: int
) -> List[float]:
    """Python fallback for position interpolation."""

    orig_h * orig_w
    new_n = new_h * new_w
    output = [0.0] * (new_n * hidden_dim)

    for pos in range(new_n):
        row = pos // new_w
        col = pos % new_w

        orig_row = float(row) * orig_h / new_h
        orig_col = float(col) * orig_w / new_w

        r0 = int(orig_row)
        c0 = int(orig_col)
        r1 = min(r0 + 1, orig_h - 1)
        c1 = min(c0 + 1, orig_w - 1)

        dr = orig_row - r0
        dc = orig_col - c0

        for d in range(hidden_dim):
            v00 = pos_embed[(r0 * orig_w + c0) * hidden_dim + d]
            v01 = pos_embed[(r0 * orig_w + c1) * hidden_dim + d]
            v10 = pos_embed[(r1 * orig_w + c0) * hidden_dim + d]
            v11 = pos_embed[(r1 * orig_w + c1) * hidden_dim + d]

            v0 = v00 * (1.0 - dc) + v01 * dc
            v1 = v10 * (1.0 - dc) + v11 * dc
            v = v0 * (1.0 - dr) + v1 * dr

            output[pos * hidden_dim + d] = v

    return output


def siglip2_vision_encoder(
    pixel_values: List[float],
    patch_embed_weight: List[float],
    pos_embed: List[float],
    transformer_weights: List[float],
    batch: int,
    channels: int,
    height: int,
    width: int,
    hidden_dim: int = 1024,
    num_heads: int = 16,
    num_layers: int = 24,
    patch_size: int = 16,
) -> List[float]:
    """
    Complete SigLIP2 Vision Encoder (C++).
    """
    lib = _get_library()

    out_h = height // patch_size
    out_w = width // patch_size
    num_patches = out_h * out_w
    output_size = batch * num_patches * hidden_dim
    output = [0.0] * output_size

    if lib is not None:
        pixel_array = (ctypes.c_float * (batch * channels * height * width))(*pixel_values)
        patch_weight_array = (ctypes.c_float * (hidden_dim * channels * patch_size * patch_size))(
            *patch_embed_weight
        )
        pos_embed_array = (ctypes.c_float * (num_patches * hidden_dim))(*pos_embed)
        transformer_array = (ctypes.c_float * len(transformer_weights))(*transformer_weights)
        output_array = (ctypes.c_float * output_size)(*output)

        lib.siglip2_vision_encoder(
            pixel_array,
            patch_weight_array,
            pos_embed_array,
            transformer_array,
            output_array,
            batch,
            channels,
            height,
            width,
            hidden_dim,
            num_heads,
            num_layers,
            patch_size,
        )

        return list(output_array)
    else:
        raise RuntimeError(
            "Vision Encoder C++ library not found - use patch_embedding() for Python fallback"
        )


def siglip2_transformer_block_fast(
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
    SigLIP2 Transformer Block - OpenMP optimized (C++).

    Implements a single transformer block with:
    - RMSNorm + QKV projection
    - Multi-head self-attention
    - Output projection + residual
    - RMSNorm + MLP (FC1 + GELU + FC2) + residual

    Uses OpenMP for parallelization across batches, positions, and heads.

    Args:
        hidden_states: Input hidden states [B, N, D]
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
        N: Number of patches/positions
        D: Hidden dimension
        num_heads: Number of attention heads (default: 16)
        intermediate_size: MLP intermediate size (default: 4096)

    Returns:
        Output hidden states [B, N, D]
    """
    lib = _get_library()

    output_size = B * N * D
    # temp_buffer layout: [q | k | v | attn_out | mlp_hidden | scores]
    # sizes: B*N*D each for q,k,v,attn_out; B*N*intermediate_size for mlp_hidden; B*num_heads*N*N for scores
    temp_buffer_size = B * N * D * 4 + B * N * intermediate_size + B * num_heads * N * N
    output = list(hidden_states)  # Copy input for in-place modification

    if lib is not None:
        hidden_array = (ctypes.c_float * output_size)(*output)
        qkv_weight_array = (ctypes.c_float * (3 * D * D))(*attn_qkv_weight)
        qkv_bias_array = (ctypes.c_float * (3 * D))(*attn_qkv_bias)
        out_weight_array = (ctypes.c_float * (D * D))(*attn_out_weight)
        out_bias_array = (ctypes.c_float * D)(*attn_out_bias)
        fc1_weight_array = (ctypes.c_float * (intermediate_size * D))(*mlp_fc1_weight)
        fc1_bias_array = (ctypes.c_float * intermediate_size)(*mlp_fc1_bias)
        fc2_weight_array = (ctypes.c_float * (D * intermediate_size))(*mlp_fc2_weight)
        fc2_bias_array = (ctypes.c_float * D)(*mlp_fc2_bias)
        ln1_weight_array = (ctypes.c_float * D)(*ln1_weight)
        ln1_bias_array = (ctypes.c_float * D)(*ln1_bias)
        ln2_weight_array = (ctypes.c_float * D)(*ln2_weight)
        ln2_bias_array = (ctypes.c_float * D)(*ln2_bias)
        temp_buffer_array = (ctypes.c_float * temp_buffer_size)()

        lib.siglip2_transformer_block_fast(
            hidden_array,
            qkv_weight_array,
            qkv_bias_array,
            out_weight_array,
            out_bias_array,
            fc1_weight_array,
            fc1_bias_array,
            fc2_weight_array,
            fc2_bias_array,
            ln1_weight_array,
            ln1_bias_array,
            ln2_weight_array,
            ln2_bias_array,
            B,
            N,
            D,
            num_heads,
            intermediate_size,
            temp_buffer_array,
        )

        return list(hidden_array)
    else:
        raise RuntimeError("Vision Encoder C++ library not found")


def get_version() -> str:
    """Get vision encoder library version."""
    lib = _get_library()
    if lib is None:
        return "N/A (using Python)"
    version = lib.get_vision_encoder_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = [
    "patch_embedding",
    "interpolate_position_embeddings",
    "siglip2_vision_encoder",
    "siglip2_transformer_block_fast",
    "get_version",
]
