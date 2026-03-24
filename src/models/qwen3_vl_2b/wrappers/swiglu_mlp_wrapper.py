#!/usr/bin/env python
"""
SwiGLU MLP - Python Wrapper com Suporte Direto a Tensores

Qwen3-VL SwiGLU MLP with C++ backend.
Suporta tanto listas Python quanto tensores diretamente (sem conversão).
"""

import ctypes
import os
from pathlib import Path
from typing import List, Optional, Union

from .memory_guard import MemoryGuard

# Import Tensor class
from inference_pio.core.engine.backend import Tensor

_lib: Optional[ctypes.CDLL] = None
_lib_tensor: Optional[ctypes.CDLL] = None  # DLL separada para tensor direct


def _load_library() -> Optional[ctypes.CDLL]:
    """Load the C++ swiglu_mlp library."""
    global _lib, _lib_tensor

    if _lib is not None and _lib_tensor is not None:
        return _lib

    # Carregar DLL principal (funções com lista Python)
    lib_name = "libswiglu_mlp.dll" if os.name == "nt" else "libswiglu_mlp.so"
    lib_path = Path(__file__).parent / lib_name

    if lib_path.exists():
        try:
            _lib = ctypes.CDLL(str(lib_path))
            _setup_function_signatures(_lib)
        except OSError as e:
            print(f"Warning: Failed to load {lib_path}: {e}")

    # Carregar DLL tensor direct (funções com ponteiro direto - SEM CONVERSÃO!)
    tensor_lib_name = (
        "libswiglu_tensor_direct.dll" if os.name == "nt" else "libswiglu_tensor_direct.so"
    )
    tensor_lib_path = Path(__file__).parent / tensor_lib_name

    if tensor_lib_path.exists():
        try:
            _lib_tensor = ctypes.CDLL(str(tensor_lib_path))
            _setup_tensor_function_signatures(_lib_tensor)
            print(f"Loaded tensor direct library: {tensor_lib_path}")
        except OSError as e:
            print(f"Warning: Failed to load {tensor_lib_path}: {e}")

    return _lib


def _setup_tensor_function_signatures(lib: ctypes.CDLL) -> None:
    """Setup signatures for tensor direct functions."""

    # qwen3_swiglu_mlp_forward_tensor (SEM CONVERSÃO!)
    lib.qwen3_swiglu_mlp_forward_tensor.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # hidden_ptr
        ctypes.POINTER(ctypes.c_float),  # gate_w_ptr
        ctypes.POINTER(ctypes.c_float),  # gate_b_ptr
        ctypes.POINTER(ctypes.c_float),  # up_w_ptr
        ctypes.POINTER(ctypes.c_float),  # up_b_ptr
        ctypes.POINTER(ctypes.c_float),  # down_w_ptr
        ctypes.POINTER(ctypes.c_float),  # down_b_ptr
        ctypes.POINTER(ctypes.c_float),  # output_ptr
        ctypes.c_int,  # B
        ctypes.c_int,  # S
        ctypes.c_int,  # D
        ctypes.c_int,  # intermediate_size
    ]
    lib.qwen3_swiglu_mlp_forward_tensor.restype = None


def _setup_function_signatures(lib: ctypes.CDLL) -> None:
    """Setup C++ function signatures for ctypes."""

    # qwen3_swiglu_mlp_forward (lista Python)
    if hasattr(lib, "qwen3_swiglu_mlp_forward"):
        lib.qwen3_swiglu_mlp_forward.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.qwen3_swiglu_mlp_forward.restype = None

    # batched_swiglu_mlp
    if hasattr(lib, "batched_swiglu_mlp"):
        lib.batched_swiglu_mlp.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.batched_swiglu_mlp.restype = None

    # get_swiglu_mlp_version
    if hasattr(lib, "get_swiglu_mlp_version"):
        lib.get_swiglu_mlp_version.argtypes = []
        lib.get_swiglu_mlp_version.restype = ctypes.c_char_p


def qwen3_swiglu_mlp_forward(
    hidden_states: Union[List[float], Tensor],
    gate_weight: Union[List[float], Tensor],
    gate_bias: Union[List[float], Tensor],
    up_weight: Union[List[float], Tensor],
    up_bias: Union[List[float], Tensor],
    down_weight: Union[List[float], Tensor],
    down_bias: Union[List[float], Tensor],
    B: int,
    S: int,
    D: int,
    intermediate_size: int = 6144,
) -> Union[List[float], Tensor]:
    """
    Qwen3 SwiGLU MLP forward pass.

    Supports both Python lists (legacy) and Tensor objects (FAST, no conversion).

    Args:
        hidden_states: Input [B, S, D] - Tensor ou lista
        gate_weight: Gate projection [intermediate, D]
        gate_bias: Gate bias [intermediate]
        up_weight: Up projection [intermediate, D]
        up_bias: Up bias [intermediate]
        down_weight: Down projection [D, intermediate]
        down_bias: Down bias [D]
        B: Batch size
        S: Sequence length
        D: Hidden dimension
        intermediate_size: MLP intermediate dimension

    Returns:
        Output [B, S, D] - mesmo tipo que hidden_states
    """
    _load_library()

    # FAST path: Tensor direto com DLL separada (SEM CONVERSÃO!)
    if isinstance(hidden_states, Tensor) and _lib_tensor is not None:
        # Debug print
        import sys

        print("[WRAPPER DEBUG] Tensor direct path starting...", file=sys.stderr)
        print(f"[WRAPPER DEBUG] hidden_states._handle={hidden_states._handle}", file=sys.stderr)
        print(f"[WRAPPER DEBUG] hidden_states.shape={hidden_states.shape}", file=sys.stderr)
        sys.stderr.flush()

        # Obter ponteiros dos dados dos tensores C++ (não o handle da struct!)
        # Tensor._handle é ponteiro para CTensor struct, precisamos do data pointer
        try:
            hidden_ptr = hidden_states._handle.contents.data
            print(f"[WRAPPER DEBUG] hidden_ptr={hidden_ptr}", file=sys.stderr)

            gate_w_ptr = gate_weight._handle.contents.data
            gate_b_ptr = gate_bias._handle.contents.data if gate_bias else None
            up_w_ptr = up_weight._handle.contents.data
            up_b_ptr = up_bias._handle.contents.data if up_bias else None
            down_w_ptr = down_weight._handle.contents.data
            down_b_ptr = down_bias._handle.contents.data if down_bias else None

            print("[WRAPPER DEBUG] All pointers obtained OK", file=sys.stderr)
            sys.stderr.flush()

        except Exception as e:
            print(f"[WRAPPER DEBUG] ERROR getting pointers: {e}", file=sys.stderr)
            sys.stderr.flush()
            raise

        # Criar tensor de output
        output = Tensor([B, S, D], device=hidden_states.device)
        output_ptr = output._handle.contents.data

        print("[WRAPPER DEBUG] Calling C++ function...", file=sys.stderr)
        sys.stderr.flush()

        # Chamar função C++ direta (ZERO conversão Python!)
        try:
            _lib_tensor.qwen3_swiglu_mlp_forward_tensor(
                hidden_ptr,
                gate_w_ptr,
                gate_b_ptr,
                up_w_ptr,
                up_b_ptr,
                down_w_ptr,
                down_b_ptr,
                output_ptr,
                B,
                S,
                D,
                intermediate_size,
            )
            print("[WRAPPER DEBUG] C++ function returned OK", file=sys.stderr)
            sys.stderr.flush()
        except Exception as e:
            print(f"[WRAPPER DEBUG] C++ function ERROR: {e}", file=sys.stderr)
            sys.stderr.flush()
            raise

        return output

    # Legacy path: Listas Python ou DLL tensor não disponível
    output_size = B * S * D
    output = [0.0] * output_size

    if _lib is not None and hasattr(_lib, "qwen3_swiglu_mlp_forward"):
        hidden_array = (ctypes.c_float * len(hidden_states))(*hidden_states)
        gate_w = (ctypes.c_float * len(gate_weight))(*gate_weight)
        gate_b = (ctypes.c_float * len(gate_bias))(*gate_bias)
        up_w = (ctypes.c_float * len(up_weight))(*up_weight)
        up_b = (ctypes.c_float * len(up_bias))(*up_bias)
        down_w = (ctypes.c_float * len(down_weight))(*down_weight)
        down_b = (ctypes.c_float * len(down_bias))(*down_bias)
        output_array = (ctypes.c_float * output_size)(*output)

        _lib.qwen3_swiglu_mlp_forward(
            hidden_array,
            gate_w,
            gate_b,
            up_w,
            up_b,
            down_w,
            down_b,
            output_array,
            B,
            S,
            D,
            intermediate_size,
        )

        return list(output_array)
    else:
        raise RuntimeError("SwiGLU MLP C++ library not found")


def batched_swiglu_mlp(
    hidden_states: Union[List[float], Tensor],
    gate_weight: Union[List[float], Tensor],
    up_weight: Union[List[float], Tensor],
    down_weight: Union[List[float], Tensor],
    total_tokens: int,
    D: int,
    intermediate_size: int = 6144,
) -> Union[List[float], Tensor]:
    """
    Batched SwiGLU MLP for multiple sequences.
    """
    # Implementar similar ao qwen3_swiglu_mlp_forward
    raise NotImplementedError("batched_swiglu_mlp not implemented for Tensor yet")


def get_version() -> str:
    """Get SwiGLU MLP library version."""
    _load_library()
    if _lib is None:
        return "N/A (using Python fallbacks)"
    version = _lib.get_swiglu_mlp_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = [
    "qwen3_swiglu_mlp_forward",
    "batched_swiglu_mlp",
    "get_version",
]
