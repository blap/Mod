"""
Inference PIO - Common Plugins
==============================

Common utilities and shared libraries for Inference PIO.

Compiled C++ libraries:
- activations_unified: SiLU, GELU, ReLU, Softmax, RMSNorm
- cpp_tensor_ops: Tensor operations (C++ ABI)
- cpp_tensor_ops_c: Tensor operations (C ABI)
- flash_attention: Flash Attention V3 CPU
- vision_encoder: SigLIP2 Vision Encoder
- distributed_attention: Multi-threaded attention
- checkpoint_loader: Model checkpoint loading
- cpu_features: CPU feature detection (AVX2, AVX-512)
- hardware_config: Hardware auto-detection (CPU, CUDA, OpenCL)
- safetensors_reader: Safetensors file reader
- parallel_tensor_loader: Parallel tensor loading
- batch_tensor_loader: Batch tensor loading
- async_prefetcher: Async prefetch cache
- lazy_tensor_loader: Lazy tensor loading
- nvme_cache: NVMe cache management
- tensor_preprocessor: Tensor preprocessing
- multi_gpu_loader: Multi-GPU support
- pipeline_heterogeneous: Heterogeneous pipeline
- cpp_loaders: Combined C++ loaders
- tile_config: Tile configuration
- sampling_ops: Token sampling operations (argmax, multinomial, top-k, top-p)

NEW OPTIMIZATIONS FOR QWEN3-VL-2B:
- kv_cache_prefix: KV Cache Prefix Matching
- vision_encoder_merged: Vision Patch Merging (2x2 pooling)
- pipeline_parallel_layers: Pipeline Parallel Layers
- dynamic_batch_scheduler: Dynamic Batch Scheduler
- adaptive_vision_tokens: Adaptive Vision Token Selection
- weight_layout_opt: Weight Layout Optimization

SM_61 OPTIMIZED DLLs (NVIDIA MX330):
- libswiglu_tensor_direct: SwiGLU MLP forward pass
- libattention_tensor_direct: Scaled dot-product attention
- libgqa: Grouped Query Attention
- liblm_head_matmul_tensor: LM Head matrix multiplication
"""

import ctypes
import os
from pathlib import Path

# Add CUDA bin directory to DLL search path BEFORE loading any DLLs (Windows only)
# This is critical for hardware_config.dll which depends on cudart64_*.dll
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

# Load compiled libraries
_loaded_libs = {}


def _load_library(name):
    """Load a shared library if it exists."""
    lib_path = _lib_dir / name
    if lib_path.exists():
        _loaded_libs[name] = ctypes.CDLL(str(lib_path))
        return _loaded_libs[name]
    return None


# Load ALL available libraries
activations_unified = _load_library("activations_unified.dll")
cpp_tensor_ops = _load_library("cpp_tensor_ops.dll")
cpp_tensor_ops_c = _load_library("cpp_tensor_ops_c.dll")
flash_attention = _load_library("flash_attention.dll")
vision_encoder = _load_library("vision_encoder.dll")
distributed_attention = _load_library("distributed_attention.dll")
checkpoint_loader = _load_library("checkpoint_loader.dll")
# cpu_features and tile_config are static libraries - already linked at compile time
# They don't need to be loaded as DLLs
cpu_features = None  # Static library, functions already available
tile_config = None  # Static library, functions already available
hardware_config = _load_library("hardware_config.dll")

# Additional loaders
safetensors_reader = _load_library("safetensors_reader.dll")
parallel_tensor_loader = _load_library("parallel_tensor_loader.dll")
batch_tensor_loader = _load_library("batch_tensor_loader.dll")
async_prefetcher = _load_library("async_prefetcher.dll")
lazy_tensor_loader = _load_library("lazy_tensor_loader.dll")
nvme_cache = _load_library("nvme_cache.dll")
tensor_preprocessor = _load_library("tensor_preprocessor.dll")
multi_gpu_loader = _load_library("multi_gpu_loader.dll")
pipeline_heterogeneous = _load_library("pipeline_heterogeneous.dll")
cpp_loaders = _load_library("cpp_loaders.dll")

# NEW OPTIMIZATIONS FOR QWEN3-VL-2B
kv_cache_prefix = _load_library("kv_cache_prefix.dll")
vision_patch_merge = _load_library("vision_patch_merge.dll")
pipeline_parallel_layers = _load_library("pipeline_parallel_layers.dll")
dynamic_batch_scheduler = _load_library("dynamic_batch_scheduler.dll")
adaptive_vision_tokens = _load_library("adaptive_vision_tokens.dll")
weight_layout_opt = _load_library("weight_layout_opt.dll")
sampling_ops = _load_library("sampling_ops.dll")

# Aliases for backward compatibility
vision_encoder_merged = vision_patch_merge  # Alias

# SM_61 OPTIMIZED DLLs (NVIDIA MX330)
swiglu_tensor_direct = _load_library("libswiglu_tensor_direct.dll")
attention_tensor_direct = _load_library("libattention_tensor_direct.dll")
gqa_lib = _load_library("libgqa.dll")  # Also available as gqa module
lm_head_matmul_tensor = _load_library("liblm_head_matmul_tensor.dll")

# Export loaded libraries
__all__ = [
    "activations_unified",
    "cpp_tensor_ops",
    "cpp_tensor_ops_c",
    "flash_attention",
    "vision_encoder",
    "distributed_attention",
    "checkpoint_loader",
    "cpu_features",
    "tile_config",
    "hardware_config",
    "safetensors_reader",
    "parallel_tensor_loader",
    "batch_tensor_loader",
    "async_prefetcher",
    "lazy_tensor_loader",
    "nvme_cache",
    "tensor_preprocessor",
    "multi_gpu_loader",
    "pipeline_heterogeneous",
    "cpp_loaders",
    # NEW OPTIMIZATIONS
    "kv_cache_prefix",
    "vision_patch_merge",
    "vision_encoder_merged",  # Alias
    "pipeline_parallel_layers",
    "dynamic_batch_scheduler",
    "adaptive_vision_tokens",
    "weight_layout_opt",
    "sampling_ops",
    # SM_61 OPTIMIZED DLLs
    "swiglu_tensor_direct",
    "attention_tensor_direct",
    "gqa_lib",
    "lm_head_matmul_tensor",
    "_loaded_libs",
]
