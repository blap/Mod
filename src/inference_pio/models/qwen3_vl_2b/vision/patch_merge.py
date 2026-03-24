"""
Vision Patch Merge Wrapper for Qwen3-VL-2B

Python interface for vision_patch_merge.dll.

Funcionalidades:
- 2x2 average pooling (256 → 64 patches)
- Weighted average pooling
- Max pooling

Usage:
    from inference_pio.models.qwen3_vl_2b.vision.patch_merge import (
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

    if _vision_patch_merge is not None:
        return _vision_patch_merge

    # Try multiple paths
    possible_paths = [
        _lib_dir.parent.parent.parent.parent / "plugins" / "common" / "vision_patch_merge.dll",
        _lib_dir / "vision_patch_merge.dll",
        _lib_dir.parent / "lib" / "vision_patch_merge.dll",
    ]

    lib_path = None
    for path in possible_paths:
        if path.exists():
            lib_path = path
            break

    if lib_path is None:
        return None

    try:
        _vision_patch_merge = ctypes.CDLL(str(lib_path))
        return _vision_patch_merge
    except Exception as e:
        print(f"[WARN] Failed to load vision_patch_merge.dll: {e}")
        return None


def _get_library():
    """Get library instance."""
    if _vision_patch_merge is None:
        _load_library()
    return _vision_patch_merge


def merge_patches_2x2(patches, patch_dim):
    """
    Merge patches with 2x2 average pooling.

    Args:
        patches: Input patches [N, patch_dim] as flat list (N*patch_dim)
        patch_dim: Patch feature dimension

    Returns:
        Merged patches [N/4, patch_dim] as flat list
    """
    lib = _get_library()
    if not lib or not patches:
        return None

    num_patches = len(patches) // patch_dim if patch_dim > 0 else 0
    if num_patches < 4:
        return patches

    # Convert to ctypes array
    arr = (ctypes.c_float * len(patches))(*patches)
    output_size = (num_patches // 4) * patch_dim
    output = (ctypes.c_float * output_size)()

    lib.merge_patches_2x2.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.merge_patches_2x2.restype = ctypes.c_int

    # C++ function returns number of output patches, not elements
    num_output_patches = lib.merge_patches_2x2(arr, num_patches, patch_dim, output)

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
    lib = _get_library()
    if not lib or not patches or not weights:
        return None

    num_patches = len(patches) // patch_dim if patch_dim > 0 else 0
    if num_patches < 4 or len(weights) != num_patches:
        return patches

    # Convert to ctypes arrays
    arr = (ctypes.c_float * len(patches))(*patches)
    w_arr = (ctypes.c_float * len(weights))(*weights)
    output_size = (num_patches // 4) * patch_dim
    output = (ctypes.c_float * output_size)()

    lib.merge_patches_weighted.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.merge_patches_weighted.restype = ctypes.c_int

    num_output_patches = lib.merge_patches_weighted(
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
    lib = _get_library()
    if not lib or not patches:
        return None

    num_patches = len(patches) // patch_dim if patch_dim > 0 else 0
    if num_patches < 4:
        return patches

    # Convert to ctypes array
    arr = (ctypes.c_float * len(patches))(*patches)
    output_size = (num_patches // 4) * patch_dim
    output = (ctypes.c_float * output_size)()

    lib.merge_patches_max.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.merge_patches_max.restype = ctypes.c_int

    num_output_patches = lib.merge_patches_max(arr, num_patches, patch_dim, output)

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
    lib = _get_library()
    if not lib:
        return num_patches // merge_factor

    lib.get_merged_patch_count.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.get_merged_patch_count.restype = ctypes.c_int

    return lib.get_merged_patch_count(num_patches, merge_factor)


def version():
    """Get version string."""
    lib = _get_library()
    if lib:
        lib.vision_patch_merge_version.restype = ctypes.c_char_p
        return lib.vision_patch_merge_version().decode("utf-8")
    return "N/A"


# Export all functions
__all__ = [
    "merge_patches_2x2",
    "merge_patches_weighted",
    "merge_patches_max",
    "get_merged_patch_count",
    "version",
]
