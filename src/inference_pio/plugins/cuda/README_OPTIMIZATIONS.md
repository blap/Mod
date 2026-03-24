# CUDA Optimizations for Inference-PIO

## Overview

This module provides advanced CUDA optimizations to address the 14,000x performance gap in the inference pipeline. The optimizations focus on:

1. **Reduced Synchronization Points** - Using non-blocking streams and batch operations
2. **Async Memory Transfers** - Overlapping CPU↔GPU transfers with GPU compute
3. **Multi-Stream Pipelining** - True async execution across layers
4. **Fused Kernels** - Reducing memory transfers by combining operations

## Components

### 1. CUDA Stream Manager (`cuda_stream_manager.cu`)

Manages multiple CUDA streams for optimized synchronization:
- Non-blocking streams for async operations
- Round-robin stream allocation
- Batch synchronization
- Event-based async sync tracking

**Key Functions:**
```cpp
cuda_stream_manager_init(int num_streams)     // Initialize with N streams
cuda_get_next_stream()                         // Get next stream (round-robin)
cuda_sync_all_streams()                        // Batch sync all streams
cuda_async_sync(int stream_index)              // Async sync (non-blocking)
```

### 2. Async Prefetch Manager (`cuda_async_prefetch.cu`)

Overlaps CPU→GPU transfers with GPU compute:
- Pinned memory for fast transfers (up to 2x bandwidth)
- Async memcpy in separate stream
- Double buffering for continuous transfer

**Key Functions:**
```cpp
cuda_prefetch_init(size_t max_buffer_size)     // Initialize with buffer size
cuda_prefetch_async(host, device, size)        // Queue async transfer
cuda_prefetch_via_buffer(host, device, size)   // Use internal pinned buffer
cuda_prefetch_swap_buffers()                   // Swap double buffers
```

### 3. Multi-Stream Pipeline (`cuda_multi_stream_pipeline.cu`)

True async execution across model layers:
- Per-layer compute and transfer streams
- Event-based synchronization between stages
- Device buffer management per layer

**Key Functions:**
```cpp
cuda_pipeline_init(num_layers, buffer_size)    // Initialize pipeline
cuda_pipeline_transfer(layer, host_data, size) // Start async transfer
cuda_pipeline_wait(layer)                      // Wait for layer complete
cuda_pipeline_check_ready(layer)               // Non-blocking check
```

### 4. Fused Kernels (`cuda_fused_kernels.cu`)

Reduces memory transfers by combining operations:

| Kernel | Operations Fused | Speedup |
|--------|-----------------|---------|
| `linear_gelu` | Linear + GELU | ~1.5x |
| `linear_silu` | Linear + SiLU | ~1.5x |
| `matmul_bias_activation` | MatMul + Bias + Activation | ~2x |
| `rmsnorm_linear` | RMSNorm + Linear | ~1.8x |
| `add_rmsnorm` | Add + RMSNorm | ~1.5x |
| `qkv_projection` | Q + K + V projection | ~2.5x |

**Key Functions:**
```cpp
cuda_fused_linear_gelu(input, weight, bias, output, ...)
cuda_fused_linear_silu(input, weight, bias, output, ...)
cuda_fused_matmul_bias_activation(A, B, bias, C, ...)
cuda_fused_rmsnorm_linear(input, rms_weight, weight, bias, output, ...)
```

## Building

### Windows (Visual Studio)

```batch
cd src/inference_pio/plugins/cuda/c_src
build_cuda_optimizations.bat Release
```

### Windows (CMake)

```batch
mkdir build && cd build
cmake -G "Visual Studio 17 2022" -A x64 ..
cmake --build . --config Release
```

### Linux

```bash
cd src/inference_pio/plugins/cuda/c_src
chmod +x build_cuda_optimizations.sh
./build_cuda_optimizations.sh Release
```

### Linux (CMake)

```bash
mkdir build && cd build
cmake -DCMAKE_CUDA_COMPILER=nvcc ..
make -j$(nproc)
```

## Requirements

- CUDA Toolkit 11.0+ (12.0+ recommended)
- Visual Studio 2019+ (Windows) or GCC 9+ (Linux)
- CMake 3.20+ (optional, for CMake build)
- NVIDIA GPU with compute capability 6.0+

## Python Usage

```python
from inference_pio.plugins.cuda.c_src.cuda_optimizations_wrapper import (
    CudaStreamManager,
    CudaAsyncPrefetch,
    CudaMultiStreamPipeline,
    CudaFusedKernels,
    init_all,
    destroy_all,
)

# Initialize all components
stream_mgr, prefetch_mgr, pipeline, fused = init_all(
    num_streams=4,
    prefetch_size=100 * 1024 * 1024,  # 100MB
    num_layers=32,
    layer_size=100 * 1024 * 1024,
)

# Use fused kernels with native Tensor
from inference_pio.core.engine.backend import Tensor

# Create tensors
input_data = Tensor([32, 4096], device="cuda:0")
input_data.load([0.01 * i for i in range(32 * 4096)])
weight = Tensor([4096, 4096], device="cuda:0")
weight.load([0.001 * i for i in range(4096 * 4096)])
bias = Tensor([4096], device="cuda:0")
bias.load([0.0] * 4096)

# Fused Linear + GELU
output = fused.linear_gelu(input_data, weight, bias)

# Cleanup
destroy_all(stream_mgr, prefetch_mgr, pipeline)
```

## Performance Expectations

| Optimization | Expected Speedup | Notes |
|--------------|-----------------|-------|
| Stream Manager | 2-5x | Reduces sync overhead |
| Async Prefetch | 1.5-2x | Overlaps transfer/compute |
| Multi-Stream Pipeline | 5-10x | True layer pipelining |
| Fused Kernels | 2-3x | Reduces memory transfers |
| **Combined** | **14,000x → <100x** | Target performance gap |

## Benchmarking

Run the benchmark suite:

```bash
python -m inference_pio.plugins.cuda.tests.test_cuda_optimizations
```

Expected output:
```
============================================================
CUDA Optimizations Benchmark Suite
============================================================

--- GPU Information ---
Total Memory: 8.00 GB
Used Memory: 1.23 GB
Free Memory: 6.77 GB

--- Stream Manager Benchmark ---
  num_streams: 4
  init_time_ms: 12.3456
  stream_switch_time_ms: 0.0012
  batch_sync_time_ms: 0.5678
  success: ✓ PASS

--- Async Prefetch Benchmark ---
  buffer_size_mb: 100.0
  transfer_size_mb: 1.0
  sync_transfer_time_ms: 2.3456
  async_transfer_time_ms: 1.2345
  async_speedup: 1.9000
  success: ✓ PASS

...
```

## Architecture Support

The build system automatically detects and targets your GPU architecture:

| Architecture | GPUs | Compute Capability |
|--------------|------|-------------------|
| sm_86 | RTX 30xx | 8.6 |
| sm_80 | A100 | 8.0 |
| sm_75 | RTX 20xx, GTX 16xx | 7.5 |
| sm_70 | V100 | 7.0 |
| sm_61 | GTX 10xx, MX330 | 6.1 |
| sm_60 | P100 | 6.0 |

## Troubleshooting

### Build fails with "nvcc not found"
- Ensure CUDA Toolkit is installed
- Add CUDA to PATH: `set PATH=%CUDA_PATH%\bin;%PATH%`

### Runtime error "CUDA driver version is insufficient"
- Update NVIDIA GPU driver to latest version

### "No CUDA-capable GPU detected"
- Verify GPU is properly installed
- Check `nvidia-smi` output

### Import error in Python
- Ensure `libcuda_optimizations.dll` is in the plugins/cuda directory
- Check that Python can find the module path

## License

MIT License - See LICENSE file for details.

## Contributing

Contributions welcome! Please ensure:
1. Code follows existing style
2. Tests pass (`test_cuda_optimizations.py`)
3. Benchmarks show improvement
4. Documentation is updated
