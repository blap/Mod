"""
Vision Patch Merge Wrapper - Python Interface

Wrapper Python para vision_patch_merge.dll
Funcionalidades:
- 2x2 average pooling (256 → 64 patches)
- Weighted average pooling
- Max pooling

Usage:
    from inference_pio.plugins.common.vision_patch_merge_wrapper import (
        merge_patches_2x2,
        merge_patches_weighted,
        merge_patches_max
    )

    # Merge 256 patches → 64 patches
    merged = merge_patches_2x2(patches, patch_dim)
"""

import ctypes
from pathlib import Path

# Get the directory of this file
_lib_dir = Path(__file__).parent

# Load vision_patch_merge.dll
_vision_patch_merge = None


def _load_library():
    """Load vision_patch_merge.dll if it exists."""
    global _vision_patch_merge
    lib_path = _lib_dir / "vision_patch_merge.dll"
    if lib_path.exists():
        try:
            _vision_patch_merge = ctypes.CDLL(str(lib_path))
            return True
        except Exception as e:
            print(f"[WARN] Failed to load vision_patch_merge.dll: {e}")
            return False
    return False


# Try to load on import
_load_library()


def merge_patches_2x2(patches, patch_dim):
    """
    Merge patches with 2x2 average pooling.

    Args:
        patches: Input patches [N, patch_dim] as flat list (N*patch_dim)
        patch_dim: Patch feature dimension

    Returns:
        Merged patches [N/4, patch_dim] as flat list
    """
    if not _vision_patch_merge or not patches:
        return None

    num_patches = len(patches) // patch_dim if patch_dim > 0 else 0
    if num_patches < 4:
        return patches

    # Convert to ctypes array
    arr = (ctypes.c_float * len(patches))(*patches)
    output_size = (num_patches // 4) * patch_dim
    output = (ctypes.c_float * output_size)()

    _vision_patch_merge.merge_patches_2x2.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    _vision_patch_merge.merge_patches_2x2.restype = ctypes.c_int

    # C++ function returns number of output patches, not elements
    num_output_patches = _vision_patch_merge.merge_patches_2x2(arr, num_patches, patch_dim, output)

    # Return full flattened output (num_output_patches * patch_dim elements)
    return list(output[: num_output_patches * patch_dim])


def merge_patches_weighted(patches, patch_dim, weights):
    """
    Merge patches with weighted average pooling.

    Args:
        patches: Input patches [N, patch_dim]
        patch_dim: Patch feature dimension
        weights: Weights for each patch [N]

    Returns:
        Merged patches [N/4, patch_dim]
    """
    if not _vision_patch_merge or not patches or not weights:
        return None

    num_patches = len(patches) // patch_dim if patch_dim > 0 else 0
    if num_patches < 4 or len(weights) != num_patches:
        return patches

    # Convert to ctypes arrays
    arr = (ctypes.c_float * len(patches))(*patches)
    w_arr = (ctypes.c_float * len(weights))(*weights)
    output_size = (num_patches // 4) * patch_dim
    output = (ctypes.c_float * output_size)()

    _vision_patch_merge.merge_patches_weighted.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    _vision_patch_merge.merge_patches_weighted.restype = ctypes.c_int

    num_output_patches = _vision_patch_merge.merge_patches_weighted(
        arr, num_patches, patch_dim, w_arr, output
    )

    return list(output[: num_output_patches * patch_dim])


def merge_patches_max(patches, patch_dim):
    """
    Merge patches with max pooling.

    Args:
        patches: Input patches [N, patch_dim]
        patch_dim: Patch feature dimension

    Returns:
        Merged patches [N/4, patch_dim]
    """
    if not _vision_patch_merge or not patches:
        return None

    num_patches = len(patches) // patch_dim if patch_dim > 0 else 0
    if num_patches < 4:
        return patches

    # Convert to ctypes array
    arr = (ctypes.c_float * len(patches))(*patches)
    output_size = (num_patches // 4) * patch_dim
    output = (ctypes.c_float * output_size)()

    _vision_patch_merge.merge_patches_max.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    _vision_patch_merge.merge_patches_max.restype = ctypes.c_int

    num_output_patches = _vision_patch_merge.merge_patches_max(arr, num_patches, patch_dim, output)

    return list(output[: num_output_patches * patch_dim])


def get_merged_patch_count(num_patches, merge_factor=4):
    """
    Get number of output patches after merging.

    Args:
        num_patches: Number of input patches
        merge_factor: Merge factor (default: 4 for 2x2)

    Returns:
        Number of output patches
    """
    if not _vision_patch_merge:
        return num_patches // merge_factor

    _vision_patch_merge.get_merged_patch_count.argtypes = [ctypes.c_int, ctypes.c_int]
    _vision_patch_merge.get_merged_patch_count.restype = ctypes.c_int

    return _vision_patch_merge.get_merged_patch_count(num_patches, merge_factor)


def version():
    """Get version string."""
    if _vision_patch_merge:
        _vision_patch_merge.vision_patch_merge_version.restype = ctypes.c_char_p
        return _vision_patch_merge.vision_patch_merge_version().decode("utf-8")
    return "N/A"


# Export all functions
__all__ = [
    "merge_patches_2x2",
    "merge_patches_weighted",
    "merge_patches_max",
    "get_merged_patch_count",
    "version",
]
