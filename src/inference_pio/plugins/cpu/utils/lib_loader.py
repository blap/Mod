"""
Standardized Library Loader for Backend Shared Libraries

Provides unified library loading with support for:
- Platform-specific extensions (.dll for Windows, .so for Linux)
- Specific target libraries (e.g., sm61, sm75 for CUDA)
- Fallback chains for robust loading
- Existence verification before loading

Usage:
    from inference_pio.plugins.cpu.utils.lib_loader import load_backend_lib

    # Load generic CUDA library
    cuda_lib = load_backend_lib("cuda")

    # Load specific CUDA target (sm61 for Pascal)
    cuda_sm61_lib = load_backend_lib("cuda", specific_target="sm61")

    # Load CPU library
    cpu_lib = load_backend_lib("cpu")
"""

import ctypes
import logging
import os
import sys
from typing import List, Optional

logger = logging.getLogger(__name__)


def load_backend_lib(
    backend_name: str,
    specific_target: Optional[str] = None,
    search_dirs: Optional[List[str]] = None,
) -> Optional[ctypes.CDLL]:
    """
    Standardized loader for backend shared libraries with priority-based fallback.

    Resolves paths for Windows (.dll) and Linux (.so) with intelligent fallback chain.

    Priority order for CUDA libraries:
    1. libtensor_ops_{specific_target}.dll (e.g., sm61, sm75, sm86)
    2. libtensor_ops.dll (generic fallback)

    Args:
        backend_name: Backend type ("cpu", "cuda", "amd", "intel")
        specific_target: Specific target architecture (e.g., "sm61" for CUDA Pascal)
        search_dirs: Optional list of additional directories to search

    Returns:
        Loaded ctypes.CDLL or None if loading failed

    Raises:
        ImportError: If library cannot be loaded after all fallback attempts
    """
    # Build library name with priority order
    lib_names = []

    if specific_target:
        # Priority 1: Specific target library (e.g., libtensor_ops_sm61)
        lib_names.append(f"libtensor_ops_{specific_target}")
        # Priority 2: Generic library as fallback
        lib_names.append("libtensor_ops")
    else:
        # Only generic library
        lib_names.append("libtensor_ops")

    # Determine platform-specific extension
    if sys.platform == "win32":
        lib_ext = ".dll"
    else:
        lib_ext = ".so"

    # Build full library filenames
    lib_files = [f"{lib_name}{lib_ext}" for lib_name in lib_names]

    # Build search paths
    search_paths = _build_search_paths(backend_name, search_dirs)

    # Try to load libraries in priority order
    last_error = None
    for lib_file in lib_files:
        for base_path in search_paths:
            full_path = os.path.join(base_path, lib_file)

            if os.path.exists(full_path):
                try:
                    # Add DLL directory to PATH for dependencies (Windows)
                    if sys.platform == "win32":
                        dll_dir = os.path.dirname(full_path)
                        if hasattr(os, "add_dll_directory"):
                            try:
                                os.add_dll_directory(dll_dir)
                            except Exception:
                                pass

                    lib = ctypes.CDLL(full_path)
                    logger.info(f"Loaded backend library: {lib_file} from {full_path}")
                    return lib

                except OSError as e:
                    last_error = e
                    logger.debug(f"Failed to load {full_path}: {e}")
                    # Continue to next path/library

    # All attempts failed
    error_msg = (
        f"Failed to load backend library for {backend_name}"
        f"{f' ({specific_target})' if specific_target else ''}. "
        f"Tried: {', '.join(lib_files)} in {len(search_paths)} directories. "
        f"Last error: {last_error}"
    )
    logger.error(error_msg)
    raise ImportError(error_msg)


def _build_search_paths(backend_name: str, custom_dirs: Optional[List[str]] = None) -> List[str]:
    """
    Build list of directories to search for libraries.

    Args:
        backend_name: Backend type for directory mapping
        custom_dirs: Optional custom directories to prepend

    Returns:
        List of absolute paths to search
    """
    search_paths = []

    # Add custom directories first (highest priority)
    if custom_dirs:
        search_paths.extend([os.path.abspath(d) for d in custom_dirs])

    # Base path relative to this file (development/source)
    # ../../plugins/{backend_name}/native_src/
    base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "plugins"))

    # Mapping for backend directory names
    backend_dir_map = {"cpu": "cpu", "cuda": "cuda", "amd": "amd", "intel": "intel"}

    target_dir = backend_dir_map.get(backend_name, backend_name)

    # Priority 1: Source tree (plugins/{backend}/native_src/)
    search_paths.append(os.path.join(base_path, target_dir, "native_src"))

    # Priority 2: Common plugins directory
    search_paths.append(os.path.join(base_path, "common"))

    # Priority 3: Standard install location (Linux)
    if sys.platform != "win32":
        search_paths.append("/usr/local/lib/inference_pio")
        search_paths.append("/usr/lib/inference_pio")

    # Priority 4: Current directory
    search_paths.append(os.getcwd())

    # Priority 5: System library paths (implicit via ctypes)
    # No need to add explicitly - ctypes will search system paths

    return search_paths


def load_backend_lib_with_fallback(
    backend_name: str,
    specific_target: Optional[str] = None,
    fallback_targets: Optional[List[str]] = None,
    **kwargs,
) -> Optional[ctypes.CDLL]:
    """
    Load backend library with multiple fallback targets.

    Attempts to load libraries in order:
    1. specific_target (if provided)
    2. fallback_targets (in order)
    3. generic library (no target)

    Args:
        backend_name: Backend type
        specific_target: Primary target to try first
        fallback_targets: List of fallback targets to try
        **kwargs: Additional arguments passed to load_backend_lib

    Returns:
        Loaded library or None if all attempts failed
    """
    # Build target priority list
    targets_to_try = []

    if specific_target:
        targets_to_try.append(specific_target)

    if fallback_targets:
        targets_to_try.extend(fallback_targets)

    # Add None (generic) as final fallback
    targets_to_try.append(None)

    # Try each target in order
    for target in targets_to_try:
        try:
            lib = load_backend_lib(backend_name, specific_target=target, **kwargs)
            if target:
                logger.info(f"Successfully loaded {backend_name} with target: {target}")
            else:
                logger.info(f"Successfully loaded generic {backend_name} library")
            return lib
        except ImportError as e:
            logger.debug(f"Failed to load {backend_name} with target {target}: {e}")
            continue

    # All attempts failed
    logger.error(f"All library loading attempts failed for {backend_name}")
    return None


def get_cuda_library_priority(compute_capability: Optional[tuple] = None) -> List[str]:
    """
    Get CUDA library priority order based on compute capability.

    Args:
        compute_capability: Tuple of (major, minor) or None to auto-detect

    Returns:
        List of library names in priority order (without extension)
    """
    if compute_capability is None:
        compute_capability = _detect_cuda_compute_capability()

    if compute_capability is None:
        # No CUDA detected, return generic only
        return ["libtensor_ops"]

    major, minor = compute_capability

    # Build priority list based on architecture
    priority = []

    # sm_61 (Pascal - GTX 10xx, MX330)
    if major == 6:
        priority.append("libtensor_ops_sm61")

    # sm_75 (Turing - RTX 20xx)
    if major == 7:
        priority.append("libtensor_ops_sm75")

    # sm_86 (Ampere - RTX 30xx)
    if major == 8:
        priority.append("libtensor_ops_sm86")

    # sm_89 (Ada Lovelace - RTX 40xx)
    if major == 8 and minor == 9:
        priority.append("libtensor_ops_sm89")

    # sm_90 (Hopper - H100)
    if major == 9:
        priority.append("libtensor_ops_sm90")

    # Always add generic as final fallback
    priority.append("libtensor_ops")

    return priority


def _detect_cuda_compute_capability() -> Optional[tuple]:
    """
    Detect CUDA compute capability.

    Returns:
        Tuple of (major, minor) or None if CUDA not available
    """
    # Try to load CUDA runtime
    if sys.platform == "win32":
        cuda_paths = [
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\cudart64_12.dll",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\cudart64_12.dll",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0\bin\cudart64_12.dll",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.0\bin\cudart64_110.dll",
            "cudart64_12.dll",
            "cudart64_11.dll",
        ]
    else:
        cuda_paths = ["libcudart.so"]

    cudart = None
    for path in cuda_paths:
        if os.path.exists(path):
            try:
                cudart = ctypes.CDLL(path)
                break
            except Exception:
                pass

    if not cudart:
        return None

    # Setup cudaDeviceGetAttribute
    cudart.cudaDeviceGetAttribute.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
    ]
    cudart.cudaDeviceGetAttribute.restype = ctypes.c_int

    # cudaDevAttrComputeCapabilityMajor = 75, cudaDevAttrComputeCapabilityMinor = 76
    major = ctypes.c_int()
    minor = ctypes.c_int()

    err = cudart.cudaDeviceGetAttribute(ctypes.byref(major), 75, 0)
    if err != 0:
        return None

    err = cudart.cudaDeviceGetAttribute(ctypes.byref(minor), 76, 0)
    if err != 0:
        return None

    return (major.value, minor.value)


__all__ = [
    "load_backend_lib",
    "load_backend_lib_with_fallback",
    "get_cuda_library_priority",
]
