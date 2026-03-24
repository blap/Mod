"""
Adaptive Vision Tokens Wrapper - Python Interface

Wrapper Python para adaptive_vision_tokens.dll
Funcionalidades:
- Importance-based patch selection
- Variance-based scoring
- Adaptive downsampling

Usage:
    from inference_pio.plugins.common.adaptive_vision_tokens_wrapper import (
        select_important_patches,
        downsample_patches,
        adaptive_token_selection
    )

    # Select important patches
    important = select_important_patches(patches, patch_dim, num_important=64)

    # Adaptive selection (keep important, downsample rest)
    combined = adaptive_token_selection(patches, patch_dim,
                                         num_important=64,
                                         downsample_factor=4)
"""

import ctypes
from pathlib import Path

# Get the directory of this file
_lib_dir = Path(__file__).parent

# Load adaptive_vision_tokens.dll
_adaptive_vision = None


def _load_library():
    """Load adaptive_vision_tokens.dll if it exists."""
    global _adaptive_vision
    lib_path = _lib_dir / "adaptive_vision_tokens.dll"
    if lib_path.exists():
        try:
            _adaptive_vision = ctypes.CDLL(str(lib_path))
            return True
        except Exception as e:
            print(f"[WARN] Failed to load adaptive_vision_tokens.dll: {e}")
            return False
    return False


# Try to load on import
_load_library()


def calculate_patch_importance(patches, patch_dim):
    """
    Calculate importance scores for all patches.

    Args:
        patches: Input patches [N, patch_dim] as flat list
        patch_dim: Patch feature dimension

    Returns:
        Importance scores [N]
    """
    if not _adaptive_vision or not patches:
        return None

    num_patches = len(patches) // patch_dim if patch_dim > 0 else 0
    if num_patches <= 0:
        return None

    # Convert to ctypes array
    arr = (ctypes.c_float * len(patches))(*patches)
    scores = (ctypes.c_float * num_patches)()

    _adaptive_vision.calculate_patch_importance.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]

    _adaptive_vision.calculate_patch_importance(arr, num_patches, patch_dim, scores)

    return list(scores)


def select_important_patches(patches, patch_dim, num_important=64):
    """
    Select top-K important patches.

    Args:
        patches: Input patches [N, patch_dim] as flat list
        patch_dim: Patch feature dimension
        num_important: Number of important patches to keep

    Returns:
        Selected patches [K, patch_dim] as flat list
    """
    if not _adaptive_vision or not patches:
        return None

    num_patches = len(patches) // patch_dim if patch_dim > 0 else 0
    if num_patches <= 0 or num_important <= 0:
        return None

    # Convert to ctypes arrays
    arr = (ctypes.c_float * len(patches))(*patches)
    output_size = num_important * patch_dim
    output = (ctypes.c_float * output_size)()
    indices = (ctypes.c_int * num_important)()

    _adaptive_vision.select_important_patches.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
    ]
    _adaptive_vision.select_important_patches.restype = ctypes.c_int

    num_selected = _adaptive_vision.select_important_patches(
        arr, num_patches, patch_dim, num_important, output, indices
    )

    return list(output[: num_selected * patch_dim])


def downsample_patches(patches, patch_dim, downsample_factor=4):
    """
    Downsample patches.

    Args:
        patches: Input patches [N, patch_dim] as flat list
        patch_dim: Patch feature dimension
        downsample_factor: Downsampling factor (e.g., 4 = 4x reduction)

    Returns:
        Downsampled patches [N/factor, patch_dim] as flat list
    """
    if not _adaptive_vision or not patches:
        return None

    num_patches = len(patches) // patch_dim if patch_dim > 0 else 0
    if num_patches <= 0:
        return None

    # Convert to ctypes array
    arr = (ctypes.c_float * len(patches))(*patches)
    num_output = (num_patches + downsample_factor - 1) // downsample_factor
    output_size = num_output * patch_dim
    output = (ctypes.c_float * output_size)()

    _adaptive_vision.downsample_patches.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    _adaptive_vision.downsample_patches.restype = ctypes.c_int

    num_out = _adaptive_vision.downsample_patches(
        arr, num_patches, patch_dim, downsample_factor, output
    )

    return list(output[: num_out * patch_dim])


def adaptive_token_selection(patches, patch_dim, num_important=64, downsample_factor=4):
    """
    Adaptive token selection: keep important, downsample others.

    Args:
        patches: Input patches [N, patch_dim] as flat list
        patch_dim: Patch feature dimension
        num_important: Number of important patches to keep
        downsample_factor: Downsampling factor for rest

    Returns:
        Combined patches [important + downsampled, patch_dim] as flat list
    """
    if not _adaptive_vision or not patches:
        return None

    num_patches = len(patches) // patch_dim if patch_dim > 0 else 0
    if num_patches <= 0:
        return None

    # Convert to ctypes array
    arr = (ctypes.c_float * len(patches))(*patches)

    # Estimate output size (important + downsampled)
    num_remaining = num_patches - num_important
    num_downsampled = (num_remaining + downsample_factor - 1) // downsample_factor
    output_size = (num_important + num_downsampled) * patch_dim
    output = (ctypes.c_float * output_size)()

    _adaptive_vision.adaptive_token_selection.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    _adaptive_vision.adaptive_token_selection.restype = ctypes.c_int

    num_out = _adaptive_vision.adaptive_token_selection(
        arr, num_patches, patch_dim, num_important, downsample_factor, output
    )

    return list(output[: num_out * patch_dim])


def version():
    """Get version string."""
    if _adaptive_vision:
        _adaptive_vision.adaptive_vision_version.restype = ctypes.c_char_p
        return _adaptive_vision.adaptive_vision_version().decode("utf-8")
    return "N/A"


# Export all functions
__all__ = [
    "calculate_patch_importance",
    "select_important_patches",
    "downsample_patches",
    "adaptive_token_selection",
    "version",
]
