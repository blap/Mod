"""
CUDA Optimizations DLL Loader with Graceful Fallback

This module provides robust loading of libcuda_optimizations.dll with:
- Automatic CUDA PATH configuration
- Graceful fallback to CPU implementation when CUDA unavailable
- Detailed error reporting for troubleshooting

Usage:
    from cuda_optimizations_loader import load_cuda_lib, CudaOptimizations
    
    # Method 1: Direct DLL loading
    lib = load_cuda_lib()
    if lib:
        # CUDA available
    else:
        # Use CPU fallback
    
    # Method 2: High-level wrapper
    cuda = CudaOptimizations()
    result = cuda.matmul(a, b)  # Auto-selects GPU or CPU
"""

import os
import sys
import ctypes
import logging
import shutil
from pathlib import Path
from typing import Optional, Any
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(name)s] %(levelname)s: %(message)s'
)


@dataclass
class CudaFunctionPointers:
    """Type-safe function pointers for CUDA optimization functions."""
    cuda_init: Optional[ctypes.CFUNCTYPE] = None
    cuda_matmul: Optional[ctypes.CFUNCTYPE] = None
    cuda_attention: Optional[ctypes.CFUNCTYPE] = None
    cuda_softmax: Optional[ctypes.CFUNCTYPE] = None
    cuda_stream_create: Optional[ctypes.CFUNCTYPE] = None
    cuda_stream_destroy: Optional[ctypes.CFUNCTYPE] = None
    cuda_async_prefetch: Optional[ctypes.CFUNCTYPE] = None
    cuda_multi_stream_pipeline: Optional[ctypes.CFUNCTYPE] = None
    cuda_fused_kernels: Optional[ctypes.CFUNCTYPE] = None
    cuda_cleanup: Optional[ctypes.CFUNCTYPE] = None


class CudaOptimizations:
    """
    High-level wrapper for CUDA optimizations with automatic CPU fallback.
    
    This class provides a unified interface that automatically selects
    GPU acceleration when available or falls back to CPU implementation.
    
    Example:
        cuda = CudaOptimizations()
        if cuda.is_available:
            print(f"Using GPU: {cuda.device_name}")
        else:
            print("Using CPU fallback")
        
        result = cuda.matmul(matrix_a, matrix_b)
    """
    
    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.lib: Optional[ctypes.CDLL] = None
        self.is_available: bool = False
        self.device_name: str = "CPU"
        self.cuda_path: Optional[str] = None
        self._functions = CudaFunctionPointers()
        
        # Attempt to load CUDA DLL
        self._load_cuda_library()
    
    def _log(self, message: str, level: str = "INFO"):
        """Log message if verbose mode is enabled."""
        if self.verbose:
            if level == "INFO":
                logger.info(message)
            elif level == "WARNING":
                logger.warning(message)
            elif level == "ERROR":
                logger.error(message)
    
    def _find_cuda_installation(self) -> Optional[Path]:
        """
        Find CUDA Toolkit installation directory.
        
        Searches in common installation paths and environment variables.
        Returns the CUDA root directory if found, None otherwise.
        """
        cuda_paths = [
            # Environment variable (highest priority)
            os.environ.get("CUDA_PATH", ""),
            os.environ.get("CUDA_HOME", ""),
            
            # Common installation paths
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.7",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11",
        ]
        
        for path_str in cuda_paths:
            if not path_str:
                continue
            cuda_path = Path(path_str)
            if cuda_path.exists() and (cuda_path / "bin" / "nvcc.exe").exists():
                return cuda_path
        
        return None
    
    def _setup_cuda_path(self) -> Optional[str]:
        """
        Add CUDA bin directory to PATH environment variable.
        
        Returns the CUDA bin directory path if found, None otherwise.
        """
        cuda_root = self._find_cuda_installation()
        if cuda_root is None:
            return None
        
        bin_dir = cuda_root / "bin"
        if not bin_dir.exists():
            return None
        
        # Add to PATH if not already present
        current_path = os.environ.get("PATH", "")
        bin_dir_str = str(bin_dir)
        if bin_dir_str not in current_path:
            os.environ["PATH"] = bin_dir_str + os.pathsep + current_path
        
        self.cuda_path = str(cuda_root)
        return bin_dir_str
    
    def _load_cuda_library(self) -> bool:
        """
        Load libcuda_optimizations.dll with error handling.
        
        Returns True if successfully loaded, False otherwise.
        """
        # Setup PATH
        cuda_bin = self._setup_cuda_path()
        if cuda_bin:
            self._log(f"Added CUDA bin to PATH: {cuda_bin}")
        
        # Find DLL
        dll_search_paths = [
            Path(__file__).parent / "libcuda_optimizations.dll",
            Path(__file__).parent / "native_src" / "libcuda_optimizations.dll",
            Path(__file__).parent.parent / "common" / "libcuda_optimizations.dll",
        ]
        
        dll_path: Optional[Path] = None
        for search_path in dll_search_paths:
            if search_path.exists():
                dll_path = search_path
                break
        
        if dll_path is None:
            self._log("CUDA DLL not found in any search path", "WARNING")
            return False
        
        self._log(f"Found CUDA DLL at: {dll_path}")
        
        # Attempt to load DLL
        try:
            self.lib = ctypes.CDLL(str(dll_path))
            self.is_available = True
            self.device_name = "CUDA GPU (sm_61)"
            self._log(f"Loaded libcuda_optimizations.dll successfully")
            self._setup_function_pointers()
            return True
            
        except OSError as e:
            error_msg = str(e)
            self._log(f"Failed to load CUDA DLL: {error_msg}", "WARNING")
            
            # Check for specific CUDA runtime errors
            if "cudart" in error_msg.lower() or "cuda" in error_msg.lower():
                self._log("CUDA runtime not found - GPU acceleration unavailable", "WARNING")
                self._log("Install CUDA Toolkit 12.9 for GPU support:", "INFO")
                self._log("  https://developer.nvidia.com/cuda-downloads", "INFO")
            elif "126" in error_msg or "127" in error_msg:
                self._log("CUDA DLL dependency missing - check CUDA installation", "WARNING")
            
            return False
    
    def _setup_function_pointers(self):
        """Setup type-safe function pointers for CUDA functions."""
        if self.lib is None:
            return
        
        # Define function signatures (adjust based on actual DLL exports)
        # Example signatures - modify based on your actual DLL interface
        
        # cuda_init() -> int
        try:
            self.lib.cuda_init.argtypes = []
            self.lib.cuda_init.restype = ctypes.c_int
            self._functions.cuda_init = self.lib.cuda_init
        except AttributeError:
            pass
        
        # cuda_cleanup() -> None
        try:
            self.lib.cuda_cleanup.argtypes = []
            self.lib.cuda_cleanup.restype = None
            self._functions.cuda_cleanup = self.lib.cuda_cleanup
        except AttributeError:
            pass
        
        # cuda_matmul(float*, float*, float*, int, int, int) -> int
        try:
            self.lib.cuda_matmul.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int
            ]
            self.lib.cuda_matmul.restype = ctypes.c_int
            self._functions.cuda_matmul = self.lib.cuda_matmul
        except AttributeError:
            pass
        
        # Add more function signatures as needed
    
    def matmul(self, a: list, b: list) -> Optional[list]:
        """
        Perform matrix multiplication on GPU (or CPU fallback).
        
        Args:
            a: Left matrix (2D list of floats)
            b: Right matrix (2D list of floats)
        
        Returns:
            Result matrix (2D list of floats) or None if operation failed
        """
        if not self.is_available or self._functions.cuda_matmul is None:
            return self._cpu_matmul(a, b)
        
        # GPU implementation via DLL
        try:
            rows_a, cols_a = len(a), len(a[0])
            rows_b, cols_b = len(b), len(b[0])
            
            if cols_a != rows_b:
                logger.error("Matrix dimensions incompatible for multiplication")
                return None
            
            # Allocate result matrix
            result = [[0.0] * cols_b for _ in range(rows_a)]
            
            # Convert to ctypes arrays
            a_flat = (ctypes.c_float * (rows_a * cols_a))(
                *[val for row in a for val in row]
            )
            b_flat = (ctypes.c_float * (rows_b * cols_b))(
                *[val for row in b for val in row]
            )
            result_flat = (ctypes.c_float * (rows_a * cols_b))()
            
            # Call CUDA function
            status = self._functions.cuda_matmul(
                result_flat, a_flat, b_flat,
                rows_a, cols_a, cols_b
            )
            
            if status != 0:
                logger.error(f"CUDA matmul failed with status {status}")
                return self._cpu_matmul(a, b)
            
            # Convert result back to 2D list
            for i in range(rows_a):
                for j in range(cols_b):
                    result[i][j] = result_flat[i * cols_b + j]
            
            return result
            
        except Exception as e:
            logger.error(f"GPU matmul error: {e}, falling back to CPU")
            return self._cpu_matmul(a, b)
    
    def _cpu_matmul(self, a: list, b: list) -> list:
        """CPU fallback for matrix multiplication."""
        rows_a, cols_a = len(a), len(a[0])
        rows_b, cols_b = len(b), len(b[0])
        
        result = [[0.0] * cols_b for _ in range(rows_a)]
        
        for i in range(rows_a):
            for j in range(cols_b):
                for k in range(cols_a):
                    result[i][j] += a[i][k] * b[k][j]
        
        return result
    
    def init(self) -> int:
        """Initialize CUDA context. Returns 0 on success."""
        if self.is_available and self._functions.cuda_init:
            return self._functions.cuda_init()
        return -1
    
    def cleanup(self):
        """Cleanup CUDA resources."""
        if self.is_available and self._functions.cuda_cleanup:
            self._functions.cuda_cleanup()
    
    def get_info(self) -> dict:
        """Get CUDA availability and configuration info."""
        return {
            "is_available": self.is_available,
            "device_name": self.device_name,
            "cuda_path": self.cuda_path,
            "dll_loaded": self.lib is not None,
        }


def load_cuda_lib(verbose: bool = True) -> Optional[ctypes.CDLL]:
    """
    Load libcuda_optimizations.dll with error handling.
    
    Args:
        verbose: If True, print detailed loading information
    
    Returns:
        ctypes.CDLL instance if successful, None otherwise
    """
    wrapper = CudaOptimizations(verbose=verbose)
    return wrapper.lib


def check_cuda_availability() -> dict:
    """
    Check CUDA availability and return detailed information.
    
    Returns:
        Dictionary with CUDA status and configuration
    """
    wrapper = CudaOptimizations(verbose=False)
    info = wrapper.get_info()
    
    # Additional system checks
    info["nvidia_smi_available"] = _check_nvidia_smi()
    info["cuda_in_path"] = _check_cuda_in_path()
    
    return info


def _check_nvidia_smi() -> bool:
    """Check if nvidia-smi is available in PATH."""
    return shutil.which("nvidia-smi") is not None


def _check_cuda_in_path() -> bool:
    """Check if CUDA bin directory is in PATH."""
    path = os.environ.get("PATH", "")
    return "CUDA" in path.upper() or "cuda" in path


if __name__ == "__main__":
    print("=" * 60)
    print("CUDA Optimizations - Availability Check")
    print("=" * 60)
    
    info = check_cuda_availability()
    
    print(f"\nnvidia-smi available: {info['nvidia_smi_available']}")
    print(f"CUDA in PATH: {info['cuda_in_path']}")
    print(f"CUDA DLL loaded: {info['dll_loaded']}")
    print(f"GPU available: {info['is_available']}")
    print(f"Device: {info['device_name']}")
    if info['cuda_path']:
        print(f"CUDA Path: {info['cuda_path']}")
    
    print("\n" + "=" * 60)
    
    # Test loading
    print("\nLoading CUDA library...")
    lib = load_cuda_lib()
    
    if lib:
        print("[SUCCESS] CUDA optimizations DLL loaded!")
        print("\nRunning basic test...")
        
        # Test with a simple operation if functions are available
        wrapper = CudaOptimizations()
        test_a = [[1.0, 2.0], [3.0, 4.0]]
        test_b = [[5.0, 6.0], [7.0, 8.0]]
        
        result = wrapper.matmul(test_a, test_b)
        if result:
            print(f"[OK] Matrix multiplication result: {result}")
    else:
        print("[INFO] CUDA not available - using CPU fallback")
        print("\nInstall CUDA Toolkit 12.9 for GPU acceleration:")
        print("  https://developer.nvidia.com/cuda-downloads")
