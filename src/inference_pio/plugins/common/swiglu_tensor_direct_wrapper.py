"""
SwiGLU Tensor Direct - Python Wrapper

SEM FALLBACK - DLL e OBRIGATORIA.

Provides Qwen3 SwiGLU MLP forward pass using C++ backend with direct tensor access.

Usage:
    from inference_pio.plugins.common.swiglu_tensor_direct_wrapper import qwen3_swiglu_mlp_forward_tensor
    from inference_pio.core.engine.backend import Tensor

    # Create tensors
    x = Tensor([batch_size, seq_len, hidden_size])
    gate_w = Tensor([intermediate_size, hidden_size])
    up_w = Tensor([intermediate_size, hidden_size])
    down_w = Tensor([hidden_size, intermediate_size])

    # Forward pass
    output = qwen3_swiglu_mlp_forward_tensor(
        hidden=x,
        gate_w=gate_w,
        up_w=up_w,
        down_w=down_w,
        intermediate_size=intermediate_size
    )
"""

import ctypes
import os
from pathlib import Path
from typing import Optional

# Import Tensor class from backend
try:
    from inference_pio.core.engine.backend import Tensor
except ImportError:
    Tensor = None


_lib: Optional[ctypes.CDLL] = None


def _load_library() -> ctypes.CDLL:
    """
    Load the C++ SwiGLU tensor direct library - SEM FALLBACK.

    Returns:
        ctypes.CDLL: Loaded library instance

    Raises:
        RuntimeError: Se DLL nao estiver disponivel
    """
    global _lib
    if _lib is not None:
        return _lib

    # Try multiple possible DLL names
    lib_names = [
        "swiglu_tensor_direct.dll",
        "libswiglu_tensor_direct.dll",
    ]

    lib_path = None
    for lib_name in lib_names:
        candidate = Path(__file__).parent / lib_name
        if candidate.exists():
            lib_path = candidate
            break

    if lib_path is None:
        raise RuntimeError(
            f"\n{'=' * 70}\n"
            f"=== SwiGLU ERROR - DLL NAO ENCONTRADA                         ===\n"
            f"{'=' * 70}\n"
            f"\n"
            f"Required DLL not found: {lib_names}\n"
            f"\n"
            f"Expected path: {Path(__file__).parent}\n"
            f"\n"
            f"This DLL is REQUIRED for SwiGLU MLP functionality.\n"
            f"Cannot continue without SwiGLU optimization.\n"
            f"\n"
            f"How to resolve:\n"
            f"  1. Ensure all DLLs are in:\n"
            f"     {os.path.dirname(__file__)}\n"
            f"  2. Run build script: python scripts/build_dlls.py\n"
            f"  3. Check that C++ build completed successfully\n"
            f"\n"
            f"{'=' * 70}\n"
        )

    try:
        _lib = ctypes.CDLL(str(lib_path))
        _setup_function_signatures(_lib)
        return _lib
    except OSError as e:
        raise RuntimeError(
            f"\n{'=' * 70}\n"
            f"=== SwiGLU ERROR - FALHA AO CARREGAR DLL                      ===\n"
            f"{'=' * 70}\n"
            f"\n"
            f"Failed to load SwiGLU DLL\n"
            f"\n"
            f"Path: {lib_path}\n"
            f"Error: {e}\n"
            f"\n"
            f"This DLL is REQUIRED for SwiGLU functionality.\n"
            f"Cannot continue without SwiGLU optimization.\n"
            f"\n"
            f"How to resolve:\n"
            f"  1. Check if DLL is corrupted - rebuild if necessary\n"
            f"  2. Ensure all dependencies are installed\n"
            f"  3. Run: python scripts/build_dlls.py\n"
            f"\n"
            f"{'=' * 70}\n"
        )


def _get_library() -> ctypes.CDLL:
    """Get library instance - SEM FALLBACK."""
    return _load_library()


def _setup_function_signatures(lib: ctypes.CDLL) -> None:
    """Setup C++ function signatures for ctypes."""

    # qwen3_swiglu_mlp_forward_tensor
    lib.qwen3_swiglu_mlp_forward_tensor.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # hidden_ptr
        ctypes.POINTER(ctypes.c_float),  # gate_w_ptr
        ctypes.POINTER(ctypes.c_float),  # gate_b_ptr (can be NULL)
        ctypes.POINTER(ctypes.c_float),  # up_w_ptr
        ctypes.POINTER(ctypes.c_float),  # up_b_ptr (can be NULL)
        ctypes.POINTER(ctypes.c_float),  # down_w_ptr
        ctypes.POINTER(ctypes.c_float),  # down_b_ptr (can be NULL)
        ctypes.POINTER(ctypes.c_float),  # output_ptr
        ctypes.c_int,  # B (batch size)
        ctypes.c_int,  # S (sequence length)
        ctypes.c_int,  # D (hidden size)
        ctypes.c_int,  # intermediate_size
    ]
    lib.qwen3_swiglu_mlp_forward_tensor.restype = None

    # get_swiglu_tensor_direct_version (optional)
    if hasattr(lib, "get_swiglu_tensor_direct_version"):
        lib.get_swiglu_tensor_direct_version.argtypes = []
        lib.get_swiglu_tensor_direct_version.restype = ctypes.c_char_p


def qwen3_swiglu_mlp_forward_tensor(
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    x: Tensor,
    gate_b: Optional[Tensor] = None,
    up_b: Optional[Tensor] = None,
    down_b: Optional[Tensor] = None,
) -> Tensor:
    """
    Qwen3 SwiGLU MLP forward pass using C++ backend - SEM FALLBACK.

    Args:
        gate: Gate weight tensor [batch_size * seq_len, intermediate_size]
        up: Up weight tensor [batch_size * seq_len, intermediate_size]
        down: Down weight tensor [intermediate_size, hidden_size]
        x: Input hidden tensor [batch_size, seq_len, hidden_size]
        gate_b: Optional gate bias [intermediate_size]
        up_b: Optional up bias [intermediate_size]
        down_b: Optional down bias [hidden_size]

    Returns:
        Output tensor [batch_size, seq_len, hidden_size]

    Raises:
        RuntimeError: Se DLL nao estiver disponivel
        ValueError: Se tensores com shapes invalidos
    """
    if Tensor is None:
        raise ImportError("Tensor class not available from inference_pio.core.engine.backend")

    lib = _get_library()  # SEM FALLBACK

    # Extract shapes
    x_shape = x.shape
    if len(x_shape) == 2:
        # [batch_size, hidden_size]
        B, S, D = x_shape[0], 1, x_shape[1]
    elif len(x_shape) == 3:
        # [batch_size, seq_len, hidden_size]
        B, S, D = x_shape
    else:
        raise ValueError(f"Invalid input tensor shape: {x_shape}")

    intermediate_size = gate.shape[-1]

    # Get data from tensors using to_list() method and flatten
    def flatten(data):
        """Flatten nested list to 1D list."""
        result = []
        if isinstance(data, (list, tuple)):
            for item in data:
                result.extend(flatten(item))
        else:
            result.append(float(data))
        return result

    try:
        x_data = flatten(x.to_list())
        gate_data = flatten(gate.to_list())
        up_data = flatten(up.to_list())
        down_data = flatten(down.to_list())
    except Exception as e:
        raise ValueError(f"Failed to extract data from tensors: {e}")

    if not x_data or not gate_data or not up_data or not down_data:
        raise ValueError("Tensor data not loaded")

    # Get raw pointers using ctypes arrays
    x_ptr = (ctypes.c_float * len(x_data))(*x_data)
    gate_ptr = (ctypes.c_float * len(gate_data))(*gate_data)
    up_ptr = (ctypes.c_float * len(up_data))(*up_data)
    down_ptr = (ctypes.c_float * len(down_data))(*down_data)

    # Bias pointers (can be NULL)
    gate_b_ptr = None
    if gate_b:
        try:
            gate_b_data = flatten(gate_b.to_list())
            gate_b_ptr = (ctypes.c_float * len(gate_b_data))(*gate_b_data)
        except Exception:
            pass

    up_b_ptr = None
    if up_b:
        try:
            up_b_data = flatten(up_b.to_list())
            up_b_ptr = (ctypes.c_float * len(up_b_data))(*up_b_data)
        except Exception:
            pass

    down_b_ptr = None
    if down_b:
        try:
            down_b_data = flatten(down_b.to_list())
            down_b_ptr = (ctypes.c_float * len(down_b_data))(*down_b_data)
        except Exception:
            pass

    # Create output tensor
    output_shape = [B, S, D] if S > 1 else [B, D]
    output = Tensor(output_shape)

    # Create output buffer
    output_size = B * S * D
    output_data = (ctypes.c_float * output_size)()

    # Call C++ function
    lib.qwen3_swiglu_mlp_forward_tensor(
        x_ptr,
        gate_ptr,
        gate_b_ptr,
        up_ptr,
        up_b_ptr,
        down_ptr,
        down_b_ptr,
        output_data,
        B,
        S,
        D,
        intermediate_size,
    )

    # Load output data into tensor
    output.load(list(output_data))

    return output


def get_version() -> str:
    """Get SwiGLU tensor direct library version."""
    lib = _get_library()
    if hasattr(lib, "get_swiglu_tensor_direct_version"):
        version = lib.get_swiglu_tensor_direct_version()
        return version.decode("utf-8") if version else "Unknown"
    return "1.0.0 (tensor direct, no fallback, no version export)"


__all__ = [
    "qwen3_swiglu_mlp_forward_tensor",
    "get_version",
]
