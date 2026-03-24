"""
Patch Embedding - Python Wrapper

Vision Patch Embedding with C++ backend.

Usage:
    from inference_pio.plugins.cpu.native_src import patch_embed

    # Patch embedding
    patches = patch_embed.patch_embedding_conv2d(
        image, weight, bias, B, C, H, W, patch_size, D
    )

    # Patch embedding with position
    patches = patch_embed.patch_embedding_with_position(
        image, weight, bias, pos_embed, B, C, H, W, patch_size, D, N
    )

    # Interpolate position embeddings
    pos_embed = patch_embed.interpolate_position_embedding(
        pos_embed_src, orig_h, orig_w, new_h, new_w, D
    )
"""

import ctypes
import os
from pathlib import Path
from typing import List, Optional

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    """Load the C++ patch_embed library."""
    global _lib
    if _lib is not None:
        return _lib

    lib_name = "libpatch_embed.dll" if os.name == "nt" else "libpatch_embed.so"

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

    # patch_embedding_conv2d
    lib.patch_embedding_conv2d.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # image
        ctypes.POINTER(ctypes.c_float),  # weight
        ctypes.POINTER(ctypes.c_float),  # bias
        ctypes.POINTER(ctypes.c_float),  # output
        ctypes.c_int,  # B
        ctypes.c_int,  # C
        ctypes.c_int,  # H
        ctypes.c_int,  # W
        ctypes.c_int,  # patch_size
        ctypes.c_int,  # D
    ]
    lib.patch_embedding_conv2d.restype = None

    # patch_embedding_with_position
    lib.patch_embedding_with_position.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # image
        ctypes.POINTER(ctypes.c_float),  # weight
        ctypes.POINTER(ctypes.c_float),  # bias
        ctypes.POINTER(ctypes.c_float),  # pos_embed
        ctypes.POINTER(ctypes.c_float),  # output
        ctypes.c_int,  # B
        ctypes.c_int,  # C
        ctypes.c_int,  # H
        ctypes.c_int,  # W
        ctypes.c_int,  # patch_size
        ctypes.c_int,  # D
        ctypes.c_int,  # N
    ]
    lib.patch_embedding_with_position.restype = None

    # interpolate_position_embedding
    lib.interpolate_position_embedding.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # pos_embed_src
        ctypes.POINTER(ctypes.c_float),  # pos_embed_out
        ctypes.c_int,  # orig_h
        ctypes.c_int,  # orig_w
        ctypes.c_int,  # new_h
        ctypes.c_int,  # new_w
        ctypes.c_int,  # D
    ]
    lib.interpolate_position_embedding.restype = None

    # batched_patch_embedding
    lib.batched_patch_embedding.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # images
        ctypes.POINTER(ctypes.c_float),  # weight
        ctypes.POINTER(ctypes.c_float),  # bias
        ctypes.POINTER(ctypes.c_float),  # output
        ctypes.c_int,  # batch
        ctypes.c_int,  # C
        ctypes.c_int,  # H
        ctypes.c_int,  # W
        ctypes.c_int,  # patch_size
        ctypes.c_int,  # D
        ctypes.c_int,  # N
    ]
    lib.batched_patch_embedding.restype = None

    # get_patch_embed_version
    lib.get_patch_embed_version.argtypes = []
    lib.get_patch_embed_version.restype = ctypes.c_char_p


def patch_embedding_conv2d(
    image: List[float],
    weight: List[float],
    bias: List[float],
    B: int,
    C: int,
    H: int,
    W: int,
    patch_size: int = 16,
    D: int = 1024,
) -> List[float]:
    """
    Patch Embedding via Conv2d.

    Args:
        image: Input image [B, C, H, W] (flattened in NCHW order)
        weight: Conv2d weight [D, C, patch, patch]
        bias: Conv2d bias [D]
        B: Batch size
        C: Channels
        H: Height
        W: Width
        patch_size: Patch size (16)
        D: Hidden dimension (1024)

    Returns:
        Output patches [B, N, D] (flattened) where N = (H/patch) * (W/patch)
    """
    lib = _get_library()
    out_h = H // patch_size
    out_w = W // patch_size
    N = out_h * out_w
    output_size = B * N * D
    output = [0.0] * output_size

    if lib is not None:
        img_array = (ctypes.c_float * (B * C * H * W))(*image)
        w_array = (ctypes.c_float * (D * C * patch_size * patch_size))(*weight)
        b_array = (ctypes.c_float * len(bias))(*bias)
        output_array = (ctypes.c_float * output_size)(*output)

        lib.patch_embedding_conv2d(
            img_array, w_array, b_array, output_array, B, C, H, W, patch_size, D
        )

        return list(output_array)
    else:
        # Fallback Python pura
        return _patch_embedding_python(image, weight, bias, B, C, H, W, patch_size, D)


def _patch_embedding_python(image, weight, bias, B, C, H, W, patch_size, D):
    """Implementação Python pura de patch embedding."""
    out_h = H // patch_size
    out_w = W // patch_size
    N = out_h * out_w
    
    result = []
    for b in range(B):
        for n in range(N):
            # Calcular posição do patch
            patch_h = (n // out_w) * patch_size
            patch_w = (n % out_w) * patch_size
            
            for d in range(D):
                val = 0.0
                for c in range(C):
                    for ph in range(patch_size):
                        for pw in range(patch_size):
                            img_idx = b * C * H * W + c * H * W + (patch_h + ph) * W + (patch_w + pw)
                            w_idx = d * C * patch_size * patch_size + c * patch_size * patch_size + ph * patch_size + pw
                            val += image[img_idx] * weight[w_idx]
                if bias:
                    val += bias[d]
                result.append(val)
    
    return result


def patch_embedding_with_position(
    image: List[float],
    weight: List[float],
    bias: List[float],
    pos_embed: List[float],
    B: int,
    C: int,
    H: int,
    W: int,
    patch_size: int = 16,
    D: int = 1024,
    N: int = 576,
) -> List[float]:
    """
    Patch Embedding with Position Embedding addition.

    Args:
        image: Input image [B, C, H, W]
        weight: Conv2d weight [D, C, patch, patch]
        bias: Conv2d bias [D]
        pos_embed: Position embedding [N, D]
        B: Batch size
        C: Channels
        H: Height
        W: Width
        patch_size: Patch size
        D: Hidden dimension
        N: Number of patches

    Returns:
        Output patches [B, N, D] (flattened)
    """
    lib = _get_library()
    output_size = B * N * D
    output = [0.0] * output_size

    if lib is not None:
        img_array = (ctypes.c_float * (B * C * H * W))(*image)
        w_array = (ctypes.c_float * (D * C * patch_size * patch_size))(*weight)
        b_array = (ctypes.c_float * len(bias))(*bias)
        pos_array = (ctypes.c_float * (N * D))(*pos_embed)
        output_array = (ctypes.c_float * output_size)(*output)

        lib.patch_embedding_with_position(
            img_array, w_array, b_array, pos_array, output_array, B, C, H, W, patch_size, D, N
        )

        return list(output_array)
    else:
        raise RuntimeError("Patch Embedding C++ library not found")


def interpolate_position_embedding(
    pos_embed_src: List[float], orig_h: int, orig_w: int, new_h: int, new_w: int, D: int
) -> List[float]:
    """
    Interpolate position embeddings for different grid sizes.

    Args:
        pos_embed_src: Source position embeddings [orig_h * orig_w, D]
        orig_h, orig_w: Original grid dimensions
        new_h, new_w: New grid dimensions
        D: Hidden dimension

    Returns:
        Output position embeddings [new_h * new_w, D]
    """
    lib = _get_library()
    new_n = new_h * new_w
    output_size = new_n * D
    output = [0.0] * output_size

    if lib is not None:
        src_array = (ctypes.c_float * (orig_h * orig_w * D))(*pos_embed_src)
        output_array = (ctypes.c_float * output_size)(*output)

        lib.interpolate_position_embedding(src_array, output_array, orig_h, orig_w, new_h, new_w, D)

        return list(output_array)
    else:
        raise RuntimeError("Patch Embedding C++ library not found")


def batched_patch_embedding(
    images: List[float],
    weight: List[float],
    bias: List[float],
    batch: int,
    C: int,
    H: int,
    W: int,
    patch_size: int = 16,
    D: int = 1024,
    N: int = 576,
) -> List[float]:
    """
    Batched patch embedding for multiple images.

    Args:
        images: Input images [batch, C, H, W] (flattened)
        weight: Conv2d weight [D, C, patch, patch]
        bias: Conv2d bias [D]
        batch: Number of images
        C: Channels
        H: Height
        W: Width
        patch_size: Patch size
        D: Hidden dimension
        N: Number of patches per image

    Returns:
        Output patches [batch * N, D] (flattened)
    """
    lib = _get_library()
    output_size = batch * N * D
    output = [0.0] * output_size

    if lib is not None:
        img_array = (ctypes.c_float * (batch * C * H * W))(*images)
        w_array = (ctypes.c_float * (D * C * patch_size * patch_size))(*weight)
        b_array = (ctypes.c_float * len(bias))(*bias)
        output_array = (ctypes.c_float * output_size)(*output)

        lib.batched_patch_embedding(
            img_array, w_array, b_array, output_array, batch, C, H, W, patch_size, D, N
        )

        return list(output_array)
    else:
        raise RuntimeError("Patch Embedding C++ library not found")


def get_version() -> str:
    """Get patch embed library version."""
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallbacks)"
    version = lib.get_patch_embed_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = [
    "patch_embedding_conv2d",
    "patch_embedding_with_position",
    "interpolate_position_embedding",
    "batched_patch_embedding",
    "get_version",
]
