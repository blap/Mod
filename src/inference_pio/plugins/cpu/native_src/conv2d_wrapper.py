"""
Conv2d - Python Wrapper

Generic 2D Convolution with C++ backend.

Supports:
- Arbitrary kernel size, stride, padding
- Grouped convolution
- Depthwise convolution
- Transpose convolution (deconvolution)

Usage:
    from inference_pio.plugins.cpu.native_src import conv2d_wrapper as conv2d

    # Generic Conv2d
    output = conv2d.conv2d_forward(
        input_data, weight, bias,
        N, C_in, H, W,
        C_out, KH, KW,
        stride, padding, groups
    )

    # Patch embedding (special case)
    patches = conv2d.conv2d_patch_embed(
        image, weight, bias,
        N, C_in, H, W,
        patch_size, C_out
    )

    # Depthwise Conv2d
    output = conv2d.conv2d_depthwise(
        input_data, weight, bias,
        N, C, H, W,
        KH, KW, stride, padding
    )

    # Pointwise Conv2d (1x1 kernel)
    output = conv2d.conv2d_pointwise(
        input_data, weight, bias,
        N, C_in, H, W, C_out
    )
"""

import ctypes
import os
from pathlib import Path
from typing import List, Optional, Tuple, Union

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    """Load the C++ conv2d library."""
    global _lib
    if _lib is not None:
        return _lib

    lib_name = "libconv2d.dll" if os.name == "nt" else "libconv2d.so"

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
            except OSError as e:
                print(f"Warning: Failed to load {lib_path}: {e}")
                continue

    return None


def _get_library() -> Optional[ctypes.CDLL]:
    """Get the loaded library."""
    return _load_library()


def _setup_function_signatures(lib: ctypes.CDLL) -> None:
    """Setup C++ function signatures for ctypes."""

    # conv2d_im2col_gemm
    lib.conv2d_im2col_gemm.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # input
        ctypes.POINTER(ctypes.c_float),  # weight
        ctypes.POINTER(ctypes.c_float),  # bias
        ctypes.POINTER(ctypes.c_float),  # output
        ctypes.c_int,  # N
        ctypes.c_int,  # C_in
        ctypes.c_int,  # H
        ctypes.c_int,  # W
        ctypes.c_int,  # C_out
        ctypes.c_int,  # KH
        ctypes.c_int,  # KW
        ctypes.c_int,  # stride
        ctypes.c_int,  # padding
        ctypes.c_int,  # groups
    ]
    lib.conv2d_im2col_gemm.restype = None

    # conv2d_direct
    lib.conv2d_direct.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # input
        ctypes.POINTER(ctypes.c_float),  # weight
        ctypes.POINTER(ctypes.c_float),  # bias
        ctypes.POINTER(ctypes.c_float),  # output
        ctypes.c_int,  # N
        ctypes.c_int,  # C_in
        ctypes.c_int,  # H
        ctypes.c_int,  # W
        ctypes.c_int,  # C_out
        ctypes.c_int,  # KH
        ctypes.c_int,  # KW
        ctypes.c_int,  # stride
        ctypes.c_int,  # padding
        ctypes.c_int,  # groups
    ]
    lib.conv2d_direct.restype = None

    # conv2d_patch_embed
    lib.conv2d_patch_embed.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # input
        ctypes.POINTER(ctypes.c_float),  # weight
        ctypes.POINTER(ctypes.c_float),  # bias
        ctypes.POINTER(ctypes.c_float),  # output
        ctypes.c_int,  # N
        ctypes.c_int,  # C_in
        ctypes.c_int,  # H
        ctypes.c_int,  # W
        ctypes.c_int,  # patch_size
        ctypes.c_int,  # C_out
    ]
    lib.conv2d_patch_embed.restype = None

    # conv2d_grouped
    lib.conv2d_grouped.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # input
        ctypes.POINTER(ctypes.c_float),  # weight
        ctypes.POINTER(ctypes.c_float),  # bias
        ctypes.POINTER(ctypes.c_float),  # output
        ctypes.c_int,  # N
        ctypes.c_int,  # C_in
        ctypes.c_int,  # H
        ctypes.c_int,  # W
        ctypes.c_int,  # C_out
        ctypes.c_int,  # KH
        ctypes.c_int,  # KW
        ctypes.c_int,  # stride
        ctypes.c_int,  # padding
        ctypes.c_int,  # groups
    ]
    lib.conv2d_grouped.restype = None

    # conv2d_depthwise
    lib.conv2d_depthwise.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # input
        ctypes.POINTER(ctypes.c_float),  # weight
        ctypes.POINTER(ctypes.c_float),  # bias
        ctypes.POINTER(ctypes.c_float),  # output
        ctypes.c_int,  # N
        ctypes.c_int,  # C
        ctypes.c_int,  # H
        ctypes.c_int,  # W
        ctypes.c_int,  # KH
        ctypes.c_int,  # KW
        ctypes.c_int,  # stride
        ctypes.c_int,  # padding
    ]
    lib.conv2d_depthwise.restype = None

    # conv2d_pointwise
    lib.conv2d_pointwise.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # input
        ctypes.POINTER(ctypes.c_float),  # weight
        ctypes.POINTER(ctypes.c_float),  # bias
        ctypes.POINTER(ctypes.c_float),  # output
        ctypes.c_int,  # N
        ctypes.c_int,  # C_in
        ctypes.c_int,  # H
        ctypes.c_int,  # W
        ctypes.c_int,  # C_out
    ]
    lib.conv2d_pointwise.restype = None

    # conv2d_transpose
    lib.conv2d_transpose.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # input
        ctypes.POINTER(ctypes.c_float),  # weight
        ctypes.POINTER(ctypes.c_float),  # bias
        ctypes.POINTER(ctypes.c_float),  # output
        ctypes.c_int,  # N
        ctypes.c_int,  # C_in
        ctypes.c_int,  # H
        ctypes.c_int,  # W
        ctypes.c_int,  # C_out
        ctypes.c_int,  # KH
        ctypes.c_int,  # KW
        ctypes.c_int,  # stride
        ctypes.c_int,  # padding
        ctypes.c_int,  # output_padding
    ]
    lib.conv2d_transpose.restype = None

    # get_conv2d_version
    lib.get_conv2d_version.argtypes = []
    lib.get_conv2d_version.restype = ctypes.c_char_p

    # get_conv2d_info
    lib.get_conv2d_info.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.get_conv2d_info.restype = None


def conv2d_forward(
    input: Union[List[float], Tuple[float, ...]],
    weight: Union[List[float], Tuple[float, ...]],
    bias: Optional[Union[List[float], Tuple[float, ...]]],
    N: int,
    C_in: int,
    H: int,
    W: int,
    C_out: int,
    kernel_size: int,
    stride: int = 1,
    padding: int = 0,
    groups: int = 1,
    use_direct: bool = False,
) -> List[float]:
    """
    Generic Conv2d forward pass.

    Args:
        input: Input tensor [N, C_in, H, W] (flattened in NCHW order)
        weight: Conv2d weight [C_out, C_in, KH, KW] (flattened)
        bias: Conv2d bias [C_out] (can be None)
        N: Batch size
        C_in: Input channels
        H: Input height
        W: Input width
        C_out: Output channels
        kernel_size: Kernel size (assumes square kernel, KH=KW=kernel_size)
        stride: Stride
        padding: Padding
        groups: Number of groups for grouped convolution
        use_direct: If True, use direct method instead of im2col+GEMM

    Returns:
        Output tensor [N, C_out, H_out, W_out] (flattened)
        where H_out = (H + 2*padding - kernel_size) // stride + 1
              W_out = (W + 2*padding - kernel_size) // stride + 1

    Raises:
        RuntimeError: If C++ library is not available
    """
    # Support both kernel_size (single) and KH/KW (separate) for backwards compat
    KH = kernel_size
    KW = kernel_size
    
    lib = _get_library()
    if lib is None:
        raise ImportError("libconv2d.dll not found - please compile the C++ backend")

    # Calculate output dimensions
    H_out = (H + 2 * padding - KH) // stride + 1
    W_out = (W + 2 * padding - KW) // stride + 1

    if H_out <= 0 or W_out <= 0:
        raise ValueError(
            f"Invalid output dimensions: H_out={H_out}, W_out={W_out}. "
            f"Check kernel size, stride, and padding."
        )

    output_size = N * C_out * H_out * W_out
    output = [0.0] * output_size

    # Convert inputs to ctypes arrays
    input_array = (ctypes.c_float * len(input))(*input)
    weight_array = (ctypes.c_float * len(weight))(*weight)

    if bias is not None and len(bias) > 0:
        bias_array = (ctypes.c_float * len(bias))(*bias)
    else:
        bias_array = None

    output_array = (ctypes.c_float * output_size)(*output)

    # Call appropriate function
    if use_direct:
        lib.conv2d_direct(
            input_array,
            weight_array,
            bias_array,
            output_array,
            N,
            C_in,
            H,
            W,
            C_out,
            KH,
            KW,
            stride,
            padding,
            groups,
        )
    else:
        lib.conv2d_im2col_gemm(
            input_array,
            weight_array,
            bias_array,
            output_array,
            N,
            C_in,
            H,
            W,
            C_out,
            KH,
            KW,
            stride,
            padding,
            groups,
        )

    return list(output_array)


def conv2d_patch_embed(
    input: Union[List[float], Tuple[float, ...]],
    weight: Union[List[float], Tuple[float, ...]],
    bias: Optional[Union[List[float], Tuple[float, ...]]],
    N: int,
    C_in: int,
    H: int,
    W: int,
    patch_size: int,
    C_out: int,
) -> List[float]:
    """
    Patch Embedding via Conv2d (special case: stride = kernel_size, padding = 0).

    This is optimized for Vision Transformer patch embedding where:
    - kernel_size = patch_size
    - stride = patch_size
    - padding = 0

    Args:
        input: Input image [N, C_in, H, W] (flattened in NCHW order)
        weight: Conv2d weight [C_out, C_in, patch_size, patch_size]
        bias: Conv2d bias [C_out] (can be None)
        N: Batch size
        C_in: Input channels (e.g., 3 for RGB)
        H: Input height
        W: Input width
        patch_size: Patch size (e.g., 14 for SigLIP2)
        C_out: Output channels / hidden dimension

    Returns:
        Output patches [N, C_out, H_out, W_out] (flattened)
        where H_out = H // patch_size, W_out = W // patch_size

    Raises:
        RuntimeError: If C++ library is not available
        ValueError: If dimensions are incompatible
    """
    lib = _get_library()
    if lib is None:
        raise ImportError("libconv2d.dll not found - please compile the C++ backend")

    # Validateste dimensions
    if H % patch_size != 0 or W % patch_size != 0:
        raise ValueError(
            f"Input dimensions must be divisible by patch_size. "
            f"Got H={H}, W={W}, patch_size={patch_size}"
        )

    H_out = H // patch_size
    W_out = W // patch_size
    output_size = N * C_out * H_out * W_out
    output = [0.0] * output_size

    # Convert inputs to ctypes arrays
    input_array = (ctypes.c_float * len(input))(*input)
    weight_array = (ctypes.c_float * len(weight))(*weight)

    if bias is not None and len(bias) > 0:
        bias_array = (ctypes.c_float * len(bias))(*bias)
    else:
        bias_array = None

    output_array = (ctypes.c_float * output_size)(*output)

    lib.conv2d_patch_embed(
        input_array, weight_array, bias_array, output_array, N, C_in, H, W, patch_size, C_out
    )

    return list(output_array)


def conv2d_depthwise(
    input: Union[List[float], Tuple[float, ...]],
    weight: Union[List[float], Tuple[float, ...]],
    bias: Optional[Union[List[float], Tuple[float, ...]]],
    N: int,
    C: int,
    H: int,
    W: int,
    kernel_size: int,
    stride: int = 1,
    padding: int = 0,
) -> List[float]:
    """
    Depthwise Conv2d (special case: groups = C_in = C_out).

    Each input channel is convolved with its own filter.

    Args:
        input: Input tensor [N, C, H, W] (flattened in NCHW order)
        weight: Depthwise weight [C, 1, KH, KW] (flattened)
        bias: Bias [C] (can be None)
        N: Batch size
        C: Channels
        H: Input height
        W: Input width
        kernel_size: Kernel size (assumes square kernel, KH=KW=kernel_size)
        stride: Stride
        padding: Padding

    Returns:
        Output tensor [N, C, H_out, W_out] (flattened)

    Raises:
        RuntimeError: If C++ library is not available
    """
    # Support both kernel_size (single) and KH/KW (separate) for backwards compat
    KH = kernel_size
    KW = kernel_size
    
    lib = _get_library()
    if lib is None:
        raise ImportError("libconv2d.dll not found - please compile the C++ backend")

    H_out = (H + 2 * padding - KH) // stride + 1
    W_out = (W + 2 * padding - KW) // stride + 1
    output_size = N * C * H_out * W_out
    output = [0.0] * output_size

    # Convert inputs to ctypes arrays
    input_array = (ctypes.c_float * len(input))(*input)
    weight_array = (ctypes.c_float * len(weight))(*weight)

    if bias is not None and len(bias) > 0:
        bias_array = (ctypes.c_float * len(bias))(*bias)
    else:
        bias_array = None

    output_array = (ctypes.c_float * output_size)(*output)

    lib.conv2d_depthwise(
        input_array, weight_array, bias_array, output_array, N, C, H, W, KH, KW, stride, padding
    )

    return list(output_array)


def conv2d_pointwise(
    input: Union[List[float], Tuple[float, ...]],
    weight: Union[List[float], Tuple[float, ...]],
    bias: Optional[Union[List[float], Tuple[float, ...]]],
    N: int,
    C_in: int,
    H: int,
    W: int,
    C_out: int,
) -> List[float]:
    """
    Pointwise Conv2d (1x1 kernel).

    Used for channel mixing without spatial interaction.

    Args:
        input: Input tensor [N, C_in, H, W] (flattened in NCHW order)
        weight: Pointwise weight [C_out, C_in] (flattened)
        bias: Bias [C_out] (can be None)
        N: Batch size
        C_in: Input channels
        H: Input height
        W: Input width
        C_out: Output channels

    Returns:
        Output tensor [N, C_out, H, W] (flattened)

    Raises:
        RuntimeError: If C++ library is not available
    """
    lib = _get_library()
    if lib is None:
        raise ImportError("libconv2d.dll not found - please compile the C++ backend")

    output_size = N * C_out * H * W
    output = [0.0] * output_size

    # Convert inputs to ctypes arrays
    input_array = (ctypes.c_float * len(input))(*input)
    weight_array = (ctypes.c_float * len(weight))(*weight)

    if bias is not None and len(bias) > 0:
        bias_array = (ctypes.c_float * len(bias))(*bias)
    else:
        bias_array = None

    output_array = (ctypes.c_float * output_size)(*output)

    lib.conv2d_pointwise(input_array, weight_array, bias_array, output_array, N, C_in, H, W, C_out)

    return list(output_array)


def conv2d_transpose(
    input: Union[List[float], Tuple[float, ...]],
    weight: Union[List[float], Tuple[float, ...]],
    bias: Optional[Union[List[float], Tuple[float, ...]]],
    N: int,
    C_in: int,
    H: int,
    W: int,
    C_out: int,
    KH: int,
    KW: int,
    stride: int,
    padding: int,
    output_padding: int = 0,
) -> List[float]:
    """
    Conv2d Transpose (Deconvolution) for upsampling.

    Args:
        input: Input tensor [N, C_in, H, W] (flattened in NCHW order)
        weight: Weight [C_in, C_out, KH, KW] (flattened)
        bias: Bias [C_out] (can be None)
        N: Batch size
        C_in: Input channels
        H: Input height
        W: Input width
        C_out: Output channels
        KH: Kernel height
        KW: Kernel width
        stride: Stride
        padding: Padding
        output_padding: Additional padding for output size adjustment

    Returns:
        Output tensor [N, C_out, H_out, W_out] (flattened)
        where H_out = (H - 1) * stride + KH - 2 * padding + output_padding
              W_out = (W - 1) * stride + KW - 2 * padding + output_padding

    Raises:
        RuntimeError: If C++ library is not available
    """
    lib = _get_library()
    if lib is None:
        raise ImportError("libconv2d.dll not found - please compile the C++ backend")

    H_out = (H - 1) * stride + KH - 2 * padding + output_padding
    W_out = (W - 1) * stride + KW - 2 * padding + output_padding
    output_size = N * C_out * H_out * W_out
    output = [0.0] * output_size

    # Convert inputs to ctypes arrays
    input_array = (ctypes.c_float * len(input))(*input)
    weight_array = (ctypes.c_float * len(weight))(*weight)

    if bias is not None and len(bias) > 0:
        bias_array = (ctypes.c_float * len(bias))(*bias)
    else:
        bias_array = None

    output_array = (ctypes.c_float * output_size)(*output)

    lib.conv2d_transpose(
        input_array,
        weight_array,
        bias_array,
        output_array,
        N,
        C_in,
        H,
        W,
        C_out,
        KH,
        KW,
        stride,
        padding,
        output_padding,
    )

    return list(output_array)


def get_version() -> str:
    """Get conv2d library version."""
    lib = _get_library()
    if lib is None:
        return "N/A (library not loaded)"
    version = lib.get_conv2d_version()
    return version.decode("utf-8") if version else "Unknown"


def get_info() -> str:
    """Get conv2d library info string."""
    lib = _get_library()
    if lib is None:
        return "N/A (library not loaded)"

    buffer_size = 256
    buffer = ctypes.create_string_buffer(buffer_size)
    lib.get_conv2d_info(buffer, buffer_size)
    return buffer.value.decode("utf-8")


def is_available() -> bool:
    """Check if C++ conv2d library is available."""
    return _get_library() is not None


# ============================================================================
# ALIASES FOR COMPATIBILITY
# ============================================================================

# Alias for use with existing code
conv2d_im2col = conv2d_forward
conv2d_generic = conv2d_forward

# Additional aliases for test compatibility
depthwise_conv2d_forward = conv2d_depthwise
pointwise_conv2d_forward = conv2d_pointwise
patch_embedding_conv2d = conv2d_patch_embed


__all__ = [
    "conv2d_forward",
    "conv2d_patch_embed",
    "conv2d_depthwise",
    "conv2d_pointwise",
    "conv2d_transpose",
    "conv2d_im2col",
    "conv2d_generic",
    "depthwise_conv2d_forward",
    "pointwise_conv2d_forward",
    "patch_embedding_conv2d",
    "get_version",
    "get_info",
    "is_available",
]
