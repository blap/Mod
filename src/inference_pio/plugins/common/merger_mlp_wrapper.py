"""
Merger MLP - Python Wrapper

Vision-Language Merger MLP with C++ backend.

Usage:
    from inference_pio.plugins.common import merger_mlp

    # Merger MLP forward pass
    output = merger_mlp.merger_mlp_forward(
        vision_features, fc1_weight, fc2_weight,
        B, N, vision_hidden, text_hidden, intermediate
    )

    # Fused Merger MLP with LayerNorm
    output = merger_mlp.fused_merger_mlp_with_layernorm(
        vision_features, ln_weight, fc1_weight, fc2_weight,
        B, N, vision_hidden, text_hidden, intermediate
    )
"""

import ctypes
import os
from pathlib import Path
from typing import List, Optional

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    """Load the C++ merger_mlp library."""
    global _lib
    if _lib is not None:
        return _lib

    lib_name = "libmerger_mlp.dll" if os.name == "nt" else "libmerger_mlp.so"
    lib_path = Path(__file__).parent / lib_name

    if lib_path.exists():
        try:
            _lib = ctypes.CDLL(str(lib_path))
            _setup_function_signatures(_lib)
            return _lib
        except OSError:
            pass

    return None


def _get_library() -> Optional[ctypes.CDLL]:
    return _load_library()


def _setup_function_signatures(lib: ctypes.CDLL) -> None:
    """Setup C++ function signatures for ctypes."""

    # merger_mlp_forward
    lib.merger_mlp_forward.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # vision_features
        ctypes.POINTER(ctypes.c_float),  # fc1_weight
        ctypes.POINTER(ctypes.c_float),  # fc1_bias
        ctypes.POINTER(ctypes.c_float),  # fc2_weight
        ctypes.POINTER(ctypes.c_float),  # fc2_bias
        ctypes.POINTER(ctypes.c_float),  # output
        ctypes.c_int,  # B
        ctypes.c_int,  # N
        ctypes.c_int,  # vision_hidden
        ctypes.c_int,  # text_hidden
        ctypes.c_int,  # intermediate
        ctypes.c_int,  # activation (0=SiLU, 1=GELU)
    ]
    lib.merger_mlp_forward.restype = None

    # fused_merger_mlp_with_layernorm
    lib.fused_merger_mlp_with_layernorm.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # vision_features
        ctypes.POINTER(ctypes.c_float),  # ln_weight
        ctypes.POINTER(ctypes.c_float),  # ln_bias
        ctypes.POINTER(ctypes.c_float),  # fc1_weight
        ctypes.POINTER(ctypes.c_float),  # fc1_bias
        ctypes.POINTER(ctypes.c_float),  # fc2_weight
        ctypes.POINTER(ctypes.c_float),  # fc2_bias
        ctypes.c_int,  # B
        ctypes.c_int,  # N
        ctypes.c_int,  # vision_hidden
        ctypes.c_int,  # text_hidden
        ctypes.c_int,  # intermediate
        ctypes.c_float,  # eps
        ctypes.c_int,  # activation
    ]
    lib.fused_merger_mlp_with_layernorm.restype = None

    # batched_merger_mlp
    lib.batched_merger_mlp.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # vision_features
        ctypes.POINTER(ctypes.c_float),  # fc1_weight
        ctypes.POINTER(ctypes.c_float),  # fc2_weight
        ctypes.POINTER(ctypes.c_float),  # output
        ctypes.c_int,  # total_patches
        ctypes.c_int,  # vision_hidden
        ctypes.c_int,  # text_hidden
        ctypes.c_int,  # intermediate
    ]
    lib.batched_merger_mlp.restype = None

    # get_merger_mlp_version
    lib.get_merger_mlp_version.argtypes = []
    lib.get_merger_mlp_version.restype = ctypes.c_char_p


def merger_mlp_forward(
    vision_features: List[float],
    fc1_weight: List[float],
    fc1_bias: List[float],
    fc2_weight: List[float],
    fc2_bias: List[float],
    B: int,
    N: int,
    vision_hidden: int = 1024,
    text_hidden: int = 2048,
    intermediate: int = 8192,
    activation: int = 0,  # 0=SiLU, 1=GELU
) -> List[float]:
    """
    Vision-Language Merger MLP forward pass.

    Args:
        vision_features: Input [B, N, vision_hidden] (flattened)
        fc1_weight: FC1 weight [intermediate, vision_hidden]
        fc1_bias: FC1 bias [intermediate]
        fc2_weight: FC2 weight [text_hidden, intermediate]
        fc2_bias: FC2 bias [text_hidden]
        B: Batch size
        N: Number of patches
        vision_hidden: Vision hidden dimension
        text_hidden: Text hidden dimension
        intermediate: Intermediate dimension
        activation: 0=SiLU, 1=GELU

    Returns:
        Output [B, N, text_hidden] (flattened)
    """
    lib = _get_library()
    output_size = B * N * text_hidden
    output = [0.0] * output_size

    if lib is not None:
        vf_array = (ctypes.c_float * len(vision_features))(*vision_features)
        fc1_w = (ctypes.c_float * len(fc1_weight))(*fc1_weight)
        fc1_b = (ctypes.c_float * len(fc1_bias))(*fc1_bias)
        fc2_w = (ctypes.c_float * len(fc2_weight))(*fc2_weight)
        fc2_b = (ctypes.c_float * len(fc2_bias))(*fc2_bias)
        output_array = (ctypes.c_float * output_size)(*output)

        lib.merger_mlp_forward(
            vf_array,
            fc1_w,
            fc1_b,
            fc2_w,
            fc2_b,
            output_array,
            B,
            N,
            vision_hidden,
            text_hidden,
            intermediate,
            activation,
        )

        return list(output_array)
    else:
        raise RuntimeError("Merger MLP C++ library not found")


def fused_merger_mlp_with_layernorm(
    vision_features: List[float],
    ln_weight: List[float],
    ln_bias: List[float],
    fc1_weight: List[float],
    fc1_bias: List[float],
    fc2_weight: List[float],
    fc2_bias: List[float],
    B: int,
    N: int,
    vision_hidden: int = 1024,
    text_hidden: int = 2048,
    intermediate: int = 8192,
    eps: float = 1e-6,
    activation: int = 0,
) -> List[float]:
    """
    Fused Merger MLP with pre-LayerNorm.

    Args:
        vision_features: Input/Output [B, N, vision_hidden]
        ln_weight: LayerNorm weight [vision_hidden]
        ln_bias: LayerNorm bias [vision_hidden]
        fc1_weight: FC1 weight [intermediate, vision_hidden]
        fc1_bias: FC1 bias [intermediate]
        fc2_weight: FC2 weight [text_hidden, intermediate]
        fc2_bias: FC2 bias [text_hidden]
        B: Batch size
        N: Number of patches
        vision_hidden: Vision hidden dimension
        text_hidden: Text hidden dimension
        intermediate: Intermediate dimension
        eps: LayerNorm epsilon
        activation: 0=SiLU, 1=GELU

    Returns:
        Output [B, N, text_hidden] (flattened)
    """
    lib = _get_library()
    output = list(vision_features)

    if lib is not None:
        vf_array = (ctypes.c_float * len(output))(*output)
        ln_w = (ctypes.c_float * len(ln_weight))(*ln_weight)
        ln_b = (ctypes.c_float * len(ln_bias))(*ln_bias)
        fc1_w = (ctypes.c_float * len(fc1_weight))(*fc1_weight)
        fc1_b = (ctypes.c_float * len(fc1_bias))(*fc1_bias)
        fc2_w = (ctypes.c_float * len(fc2_weight))(*fc2_weight)
        fc2_b = (ctypes.c_float * len(fc2_bias))(*fc2_bias)

        lib.fused_merger_mlp_with_layernorm(
            vf_array,
            ln_w,
            ln_b,
            fc1_w,
            fc1_b,
            fc2_w,
            fc2_b,
            B,
            N,
            vision_hidden,
            text_hidden,
            intermediate,
            eps,
            activation,
        )

        return list(vf_array)
    else:
        raise RuntimeError("Merger MLP C++ library not found")


def batched_merger_mlp(
    vision_features: List[float],
    fc1_weight: List[float],
    fc2_weight: List[float],
    total_patches: int,
    vision_hidden: int = 1024,
    text_hidden: int = 2048,
    intermediate: int = 8192,
) -> List[float]:
    """
    Batched Merger MLP for multiple images.

    Args:
        vision_features: Input [total_patches, vision_hidden]
        fc1_weight: FC1 weight [intermediate, vision_hidden]
        fc2_weight: FC2 weight [text_hidden, intermediate]
        total_patches: Total patches (batch * N)
        vision_hidden: Vision hidden dimension
        text_hidden: Text hidden dimension
        intermediate: Intermediate dimension

    Returns:
        Output [total_patches, text_hidden] (flattened)
    """
    lib = _get_library()
    output_size = total_patches * text_hidden
    output = [0.0] * output_size

    if lib is not None:
        vf_array = (ctypes.c_float * len(vision_features))(*vision_features)
        fc1_w = (ctypes.c_float * len(fc1_weight))(*fc1_weight)
        fc2_w = (ctypes.c_float * len(fc2_weight))(*fc2_weight)
        output_array = (ctypes.c_float * output_size)(*output)

        lib.batched_merger_mlp(
            vf_array,
            fc1_w,
            fc2_w,
            output_array,
            total_patches,
            vision_hidden,
            text_hidden,
            intermediate,
        )

        return list(output_array)
    else:
        raise RuntimeError("Merger MLP C++ library not found")


def get_version() -> str:
    """Get Merger MLP library version."""
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallbacks)"
    version = lib.get_merger_mlp_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = [
    "merger_mlp_forward",
    "fused_merger_mlp_with_layernorm",
    "batched_merger_mlp",
    "get_version",
]
