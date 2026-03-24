"""
Hardware Config Wrapper - Auto-Detection de Hardware

Wrapper Python para a DLL hardware_config.dll
Detecta automaticamente:
- CPU: Cores, threads
- CUDA: GPUs NVIDIA, VRAM
- OpenCL: GPUs Intel/AMD
- Recomenda configuração ótima

Usage:
    from inference_pio.plugins.common.hardware_config_wrapper import (
        detect_all_hardware,
        get_recommended_cpu_threads,
        get_recommended_gpu_layers,
        calculate_optimal_config
    )

    # Detectar hardware
    detect_all_hardware()

    # Obter recomendações
    gpu_layers = get_recommended_gpu_layers()
    cpu_layers = get_recommended_cpu_layers()
    cpu_threads = get_recommended_cpu_threads()
"""

import ctypes
import os
from pathlib import Path

# Add CUDA bin directory to DLL search path before loading DLL (Windows only)
# This must be done BEFORE loading any DLL that depends on CUDA
if os.name == "nt":
    cuda_paths = [
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.7\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.2\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.7\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.6\bin",
    ]
    for cuda_path in cuda_paths:
        if os.path.exists(cuda_path):
            # Use SetDllDirectory to add CUDA to DLL search path
            try:
                ctypes.windll.kernel32.SetDllDirectoryW(cuda_path)
            except Exception:
                pass
            # Python 3.8+ uses add_dll_directory for DLL search path
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(cuda_path)
                except Exception:
                    pass
            # Also update PATH for compatibility
            os.environ["PATH"] = cuda_path + ";" + os.environ.get("PATH", "")
            break

# Get the directory of this file
_lib_dir = Path(__file__).parent

# Load hardware_config.dll
_hardware_config = None


def _load_hardware_config():
    """Load hardware_config.dll if it exists."""
    global _hardware_config
    lib_path = _lib_dir / "hardware_config.dll"
    if lib_path.exists():
        try:
            _hardware_config = ctypes.CDLL(str(lib_path))
            return True
        except Exception as e:
            print(f"[WARN] Failed to load hardware_config.dll: {e}")
            return False
    return False


# Try to load on import
_load_hardware_config()


def detect_all_hardware():
    """Detect all hardware (CPU, CUDA, OpenCL)."""
    if _hardware_config:
        _hardware_config.detect_all_hardware()


def detect_cpu():
    """Detect CPU information."""
    if _hardware_config:
        _hardware_config.detect_cpu()


def detect_cuda():
    """Detect CUDA GPUs."""
    if _hardware_config:
        _hardware_config.detect_cuda()


def detect_opencl():
    """Detect OpenCL devices (Intel/AMD GPUs)."""
    if _hardware_config:
        _hardware_config.detect_opencl()


def get_recommended_cpu_threads():
    """Get recommended number of CPU threads."""
    if _hardware_config:
        _hardware_config.get_recommended_cpu_threads.restype = ctypes.c_int
        return _hardware_config.get_recommended_cpu_threads()
    return 4


def is_cuda_available():
    """Check if CUDA is available."""
    if _hardware_config:
        _hardware_config.is_cuda_available.restype = ctypes.c_int
        return bool(_hardware_config.is_cuda_available())
    return False


def get_cuda_device_count():
    """Get number of CUDA devices."""
    if _hardware_config:
        _hardware_config.get_cuda_device_count.restype = ctypes.c_int
        return _hardware_config.get_cuda_device_count()
    return 0


def get_cuda_memory_mb():
    """Get CUDA device memory in MB."""
    if _hardware_config:
        _hardware_config.get_cuda_memory_mb.restype = ctypes.c_size_t
        return _hardware_config.get_cuda_memory_mb()
    return 0


def get_cuda_compute_capability():
    """Get CUDA compute capability (e.g., 61 for sm_61)."""
    if _hardware_config:
        _hardware_config.get_cuda_compute_capability.restype = ctypes.c_int
        return _hardware_config.get_cuda_compute_capability()
    return 0


def is_opencl_available():
    """Check if OpenCL is available."""
    if _hardware_config:
        _hardware_config.is_opencl_available.restype = ctypes.c_int
        return bool(_hardware_config.is_opencl_available())
    return False


def calculate_optimal_config(total_layers=28):
    """Calculate optimal GPU/CPU split for given number of layers."""
    if _hardware_config:
        _hardware_config.calculate_optimal_config(ctypes.c_int(total_layers))


def get_recommended_gpu_layers(total_layers=28):
    """Get recommended number of GPU layers."""
    if _hardware_config:
        calculate_optimal_config(total_layers)
        _hardware_config.get_recommended_gpu_layers.restype = ctypes.c_int
        return _hardware_config.get_recommended_gpu_layers()
    return 0


def get_recommended_cpu_layers(total_layers=28):
    """Get recommended number of CPU layers."""
    if _hardware_config:
        calculate_optimal_config(total_layers)
        _hardware_config.get_recommended_cpu_layers.restype = ctypes.c_int
        return _hardware_config.get_recommended_cpu_layers()
    return total_layers


def get_estimated_tps():
    """Get estimated tokens per second."""
    if _hardware_config:
        _hardware_config.get_estimated_tps.restype = ctypes.c_int
        return _hardware_config.get_estimated_tps()
    return 0


def get_hardware_summary():
    """Get hardware summary as dictionary."""
    summary = {
        "cpu_threads": get_recommended_cpu_threads(),
        "cuda_available": is_cuda_available(),
        "cuda_devices": get_cuda_device_count(),
        "cuda_memory_mb": get_cuda_memory_mb(),
        "cuda_compute": get_cuda_compute_capability(),
        "opencl_available": is_opencl_available(),
        "recommended_gpu_layers": get_recommended_gpu_layers(),
        "recommended_cpu_layers": get_recommended_cpu_layers(),
        "estimated_tps": get_estimated_tps(),
    }
    return summary


def print_hardware_summary():
    """Print hardware summary."""
    summary = get_hardware_summary()

    print("=" * 60)
    print("HARDWARE SUMMARY")
    print("=" * 60)
    print(f"CPU Threads: {summary['cpu_threads']}")
    print(f"CUDA Available: {summary['cuda_available']}")
    if summary["cuda_available"]:
        print(f"  - Devices: {summary['cuda_devices']}")
        print(f"  - VRAM: {summary['cuda_memory_mb']} MB")
        print(f"  - Compute: sm_{summary['cuda_compute']}")
    print(f"OpenCL Available: {summary['opencl_available']}")
    print()
    print("RECOMMENDED CONFIG:")
    print(f"  GPU Layers: {summary['recommended_gpu_layers']}")
    print(f"  CPU Layers: {summary['recommended_cpu_layers']}")
    print(f"  CPU Threads: {summary['cpu_threads']}")
    print(f"  Estimated TPS: {summary['estimated_tps']}")
    print("=" * 60)


# Export all functions
__all__ = [
    "detect_all_hardware",
    "detect_cpu",
    "detect_cuda",
    "detect_opencl",
    "get_recommended_cpu_threads",
    "is_cuda_available",
    "get_cuda_device_count",
    "get_cuda_memory_mb",
    "get_cuda_compute_capability",
    "is_opencl_available",
    "calculate_optimal_config",
    "get_recommended_gpu_layers",
    "get_recommended_cpu_layers",
    "get_estimated_tps",
    "get_hardware_summary",
    "print_hardware_summary",
]
