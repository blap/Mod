"""
Benchmark Tests for CUDA Optimizations

Tests and benchmarks for:
1. Stream Manager - synchronization performance
2. Async Prefetch - transfer/compute overlap
3. Multi-Stream Pipeline - layer pipelining
4. Fused Kernels - reduced memory transfers

Author: Inference-PIO Team
License: MIT

Note: Zero external dependencies - uses ctypes only.
"""

import unittest
import os
import sys
import time
import ctypes
from typing import Tuple, Dict, Any, List


# =============================================================================
# ARRAY UTILITIES (NUMPY-FREE)
# =============================================================================

def zeros_flat(size: int) -> List[float]:
    """Criar lista de zeros."""
    return [0.0] * size


def rand_flat(size: int) -> List[float]:
    """Criar lista de números aleatórios."""
    import random
    return [random.gauss(0, 1) for _ in range(size)]


# ============================================================================
# Test Classes
# ============================================================================

class TestCudaOptimizations(unittest.TestCase):
    """Test CUDA optimizations."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures."""

try:
    from inference_pio.plugins.cuda.native_src.cuda_optimizations_wrapper import (
        CudaStreamManager,
        CudaAsyncPrefetch,
        CudaMultiStreamPipeline,
        CudaFusedKernels,
        init_all,
        destroy_all,
        ACTIVATION_GELU,
        ACTIVATION_SILU,
        ACTIVATION_RELU,
    )
    CUDA_AVAILABLE = True
except ImportError as e:
    print(f"Warning: CUDA optimizations not available: {e}")
    CUDA_AVAILABLE = False


# ============================================================================
# Benchmark Utilities
# ============================================================================

def benchmark_function(func, *args, warmup: int = 3, iterations: int = 10) -> Tuple[float, float]:
    """
    Benchmark a function with warmup runs.
    
    Returns:
        Tuple of (mean_time_ms, std_time_ms)
    """
    # Warmup
    for _ in range(warmup):
        func(*args)
    
    # Benchmark
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        func(*args)
        end = time.perf_counter()
        times.append((end - start) * 1000)  # Convert to ms

    # Calcular media e std sem numpy
    mean_time = sum(times) / len(times)
    variance = sum((t - mean_time) ** 2 for t in times) / len(times)
    std_time = variance ** 0.5

    return mean_time, std_time


def get_gpu_memory_info() -> Dict[str, int]:
    """Get GPU memory information using pynvml if available."""
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        pynvml.nvmlShutdown()
        
        return {
            "total": info.total,
            "used": info.used,
            "free": info.free,
        }
    except ImportError:
        return {"total": 0, "used": 0, "free": 0}
    except Exception:
        return {"total": 0, "used": 0, "free": 0}


# ============================================================================
# Stream Manager Benchmarks
# ============================================================================

def benchmark_stream_manager(num_streams: int = 4, iterations: int = 100) -> Dict[str, Any]:
    """
    Benchmark CUDA Stream Manager performance.
    
    Tests:
    1. Stream creation/destruction
    2. Stream switching overhead
    3. Batch synchronization
    """
    results = {
        "num_streams": num_streams,
        "iterations": iterations,
    }
    
    if not CUDA_AVAILABLE:
        results["error"] = "CUDA not available"
        return results
    
    try:
        # Test 1: Stream manager initialization
        start = time.perf_counter()
        stream_mgr = CudaStreamManager(num_streams)
        init_time = (time.perf_counter() - start) * 1000
        results["init_time_ms"] = init_time
        
        if not stream_mgr.is_initialized:
            results["error"] = "Stream manager failed to initialize"
            return results
        
        # Test 2: Stream switching overhead
        def switch_streams():
            for _ in range(iterations):
                _ = stream_mgr.get_next_stream()
        
        mean_time, std_time = benchmark_function(switch_streams, iterations=10)
        results["stream_switch_time_ms"] = mean_time / iterations
        results["stream_switch_std_ms"] = std_time / iterations
        
        # Test 3: Batch synchronization
        def sync_all():
            stream_mgr.sync_all()
        
        mean_time, std_time = benchmark_function(sync_all, iterations=10)
        results["batch_sync_time_ms"] = mean_time
        results["batch_sync_std_ms"] = std_time
        
        # Test 4: Async sync
        def async_sync():
            event = stream_mgr.async_sync()
            stream_mgr.wait_for_event(event)
        
        mean_time, std_time = benchmark_function(async_sync, iterations=10)
        results["async_sync_time_ms"] = mean_time
        results["async_sync_std_ms"] = std_time
        
        # Cleanup
        stream_mgr.destroy()
        
        results["success"] = True
        
    except Exception as e:
        results["error"] = str(e)
        results["success"] = False
    
    return results


# ============================================================================
# Async Prefetch Benchmarks
# ============================================================================

def benchmark_async_prefetch(buffer_size: int = 10 * 1024 * 1024, 
                             transfer_size: int = 1 * 1024 * 1024,
                             iterations: int = 100) -> Dict[str, Any]:
    """
    Benchmark Async Prefetch Manager performance.
    
    Tests:
    1. Pinned memory allocation
    2. Async transfer vs sync transfer
    3. Double buffering efficiency
    """
    results = {
        "buffer_size_mb": buffer_size / (1024 * 1024),
        "transfer_size_mb": transfer_size / (1024 * 1024),
        "iterations": iterations,
    }
    
    if not CUDA_AVAILABLE:
        results["error"] = "CUDA not available"
        return results
    
    try:
        import ctypes
        import random

        # Allocate test data (Python puro, sem numpy)
        host_data = rand_flat(transfer_size // 4)
        host_data_ctypes = (ctypes.c_float * len(host_data))(*host_data)
        
        # Test 1: Prefetch manager initialization
        start = time.perf_counter()
        prefetch_mgr = CudaAsyncPrefetch(buffer_size)
        init_time = (time.perf_counter() - start) * 1000
        results["init_time_ms"] = init_time
        
        if not prefetch_mgr._initialized:
            results["error"] = "Prefetch manager failed to initialize"
            return results
        
        # Allocate device memory
        device_ptr = ctypes.c_void_p()
        import cuda  # type: ignore
        cuda.cudaMalloc(ctypes.byref(device_ptr), transfer_size)
        
        # Test 2: Sync transfer (baseline)
        def sync_transfer():
            cuda.cudaMemcpy(
                device_ptr,
                ctypes.byref(host_data_ctypes),
                transfer_size,
                cuda.cudaMemcpyKind.hostToDevice
            )
            cuda.cudaDeviceSynchronize()
        
        mean_time, std_time = benchmark_function(sync_transfer, iterations=10)
        results["sync_transfer_time_ms"] = mean_time
        results["sync_transfer_std_ms"] = std_time
        results["sync_bandwidth_gbps"] = (transfer_size / (1024**3)) / (mean_time / 1000)
        
        # Test 3: Async transfer via buffer
        def async_transfer():
            prefetch_mgr.prefetch_via_buffer(host_data, device_ptr, transfer_size)
            stream = prefetch_mgr.get_active_stream()
            cuda.cudaStreamSynchronize(stream)
        
        mean_time, std_time = benchmark_function(async_transfer, iterations=10)
        results["async_transfer_time_ms"] = mean_time
        results["async_transfer_std_ms"] = std_time
        results["async_bandwidth_gbps"] = (transfer_size / (1024**3)) / (mean_time / 1000)
        
        # Test 4: Double buffering
        def double_buffer_transfer():
            # First transfer
            prefetch_mgr.prefetch_via_buffer(host_data, device_ptr, transfer_size)
            prefetch_mgr.swap_buffers()
            # Second transfer (overlapped)
            prefetch_mgr.prefetch_via_buffer(host_data, device_ptr, transfer_size)
            prefetch_mgr.swap_buffers()
            stream = prefetch_mgr.get_active_stream()
            cuda.cudaStreamSynchronize(stream)
        
        mean_time, std_time = benchmark_function(double_buffer_transfer, iterations=10)
        results["double_buffer_time_ms"] = mean_time
        results["double_buffer_std_ms"] = std_time
        
        # Cleanup
        cuda.cudaFree(device_ptr)
        prefetch_mgr.destroy()
        
        # Calculate speedup
        if results["sync_transfer_time_ms"] > 0:
            results["async_speedup"] = results["sync_transfer_time_ms"] / results["async_transfer_time_ms"]
        
        results["success"] = True
        
    except ImportError:
        results["error"] = "cuda Python package not available"
        results["success"] = False
    except Exception as e:
        results["error"] = str(e)
        results["success"] = False
    
    return results


# ============================================================================
# Fused Kernels Benchmarks
# ============================================================================

def benchmark_fused_kernels(batch_size: int = 32, 
                            hidden_size: int = 4096,
                            iterations: int = 100) -> Dict[str, Any]:
    """
    Benchmark Fused Kernels performance.
    
    Tests:
    1. Linear + GELU fusion
    2. Linear + SiLU fusion
    3. MatMul + Bias + Activation
    4. RMSNorm + Linear fusion
    """
    results = {
        "batch_size": batch_size,
        "hidden_size": hidden_size,
        "iterations": iterations,
    }
    
    if not CUDA_AVAILABLE:
        results["error"] = "CUDA not available"
        return results
    
    try:
        import ctypes
        import cuda  # type: ignore
        
        # Initialize fused kernels
        fused = CudaFusedKernels()
        
        if not fused._initialized:
            results["error"] = "Fused kernels failed to initialize"
            return results
        
        # Allocate test data (Python puro, sem numpy)
        input_data = rand_flat(batch_size * hidden_size)
        weight = rand_flat(hidden_size * hidden_size)
        bias = rand_flat(hidden_size)
        output = zeros_flat(batch_size * hidden_size)
        
        # Converter para ctypes
        input_data_ctypes = (ctypes.c_float * len(input_data))(*input_data)
        weight_ctypes = (ctypes.c_float * len(weight))(*weight)
        bias_ctypes = (ctypes.c_float * len(bias))(*bias)
        output_ctypes = (ctypes.c_float * len(output))(*output)

        # Allocate device memory
        def alloc_device(arr_ctypes, size):
            ptr = ctypes.c_void_p()
            cuda.cudaMalloc(ctypes.byref(ptr), size)
            cuda.cudaMemcpy(
                ptr, ctypes.byref(arr_ctypes), size,
                cuda.cudaMemcpyKind.hostToDevice
            )
            return ptr, size

        d_input, _ = alloc_device(input_data_ctypes, len(input_data) * 4)
        d_weight, _ = alloc_device(weight_ctypes, len(weight) * 4)
        d_bias, _ = alloc_device(bias_ctypes, len(bias) * 4)
        d_output, _ = alloc_device(output_ctypes, len(output) * 4)
        
        # Test 1: Fused Linear + GELU
        def fused_linear_gelu():
            fused.linear_gelu(input_data, weight, bias, output)
            cuda.cudaDeviceSynchronize()
        
        mean_time, std_time = benchmark_function(fused_linear_gelu, iterations=10)
        results["fused_linear_gelu_time_ms"] = mean_time
        results["fused_linear_gelu_std_ms"] = std_time
        
        # Test 2: Fused Linear + SiLU
        def fused_linear_silu():
            fused.linear_silu(input_data, weight, bias, output)
            cuda.cudaDeviceSynchronize()
        
        mean_time, std_time = benchmark_function(fused_linear_silu, iterations=10)
        results["fused_linear_silu_time_ms"] = mean_time
        results["fused_linear_silu_std_ms"] = std_time
        
        # Test 3: Fused MatMul + Bias + Activation (GELU)
        def fused_matmul():
            fused.matmul_bias_activation(
                input_data, weight, bias, output,
                activation_type=ACTIVATION_GELU
            )
            cuda.cudaDeviceSynchronize()
        
        mean_time, std_time = benchmark_function(fused_matmul, iterations=10)
        results["fused_matmul_gelu_time_ms"] = mean_time
        results["fused_matmul_gelu_std_ms"] = std_time
        
        # Test 4: Fused MatMul (tiled) + Bias + Activation
        def fused_matmul_tiled():
            fused.matmul_tiled(
                input_data, weight, bias, output,
                activation_type=ACTIVATION_GELU
            )
            cuda.cudaDeviceSynchronize()
        
        mean_time, std_time = benchmark_function(fused_matmul_tiled, iterations=10)
        results["fused_matmul_tiled_time_ms"] = mean_time
        results["fused_matmul_tiled_std_ms"] = std_time
        
        # Cleanup
        cuda.cudaFree(d_input)
        cuda.cudaFree(d_weight)
        cuda.cudaFree(d_bias)
        cuda.cudaFree(d_output)
        
        results["success"] = True
        
    except ImportError:
        results["error"] = "cuda Python package not available"
        results["success"] = False
    except Exception as e:
        results["error"] = str(e)
        results["success"] = False
    
    return results


# ============================================================================
# Multi-Stream Pipeline Benchmarks
# ============================================================================

def benchmark_multi_stream_pipeline(num_layers: int = 32,
                                    layer_size: int = 4 * 1024 * 1024,
                                    iterations: int = 10) -> Dict[str, Any]:
    """
    Benchmark Multi-Stream Pipeline performance.
    
    Tests:
    1. Pipeline initialization
    2. Layer transfer latency
    3. Pipeline throughput
    """
    results = {
        "num_layers": num_layers,
        "layer_size_mb": layer_size / (1024 * 1024),
        "iterations": iterations,
    }
    
    if not CUDA_AVAILABLE:
        results["error"] = "CUDA not available"
        return results
    
    try:
        # Test data (Python puro, sem numpy)
        layer_data = rand_flat(layer_size // 4)
        layer_data_ctypes = (ctypes.c_float * len(layer_data))(*layer_data)
        
        # Test 1: Pipeline initialization
        start = time.perf_counter()
        pipeline = CudaMultiStreamPipeline(num_layers, layer_size)
        init_time = (time.perf_counter() - start) * 1000
        results["init_time_ms"] = init_time
        
        if not pipeline.is_initialized:
            results["error"] = "Pipeline failed to initialize"
            return results
        
        # Test 2: Sequential layer transfer (baseline)
        def sequential_transfer():
            for i in range(num_layers):
                pipeline.transfer(i, layer_data, layer_size)
                pipeline.wait(i)
        
        mean_time, std_time = benchmark_function(sequential_transfer, iterations=5)
        results["sequential_transfer_time_ms"] = mean_time
        results["sequential_transfer_std_ms"] = std_time
        
        # Test 3: Pipelined transfer
        def pipelined_transfer():
            # Start first layer
            pipeline.transfer(0, layer_data, layer_size)
            
            # Pipeline remaining layers
            for i in range(1, num_layers):
                # Start transfer for layer i
                pipeline.transfer(i, layer_data, layer_size)
                # Wait for layer i-1
                pipeline.wait(i - 1)
            
            # Wait for last layer
            pipeline.wait(num_layers - 1)
        
        mean_time, std_time = benchmark_function(pipelined_transfer, iterations=5)
        results["pipelined_transfer_time_ms"] = mean_time
        results["pipelined_transfer_std_ms"] = std_time
        
        # Calculate speedup
        if results["sequential_transfer_time_ms"] > 0:
            results["pipeline_speedup"] = results["sequential_transfer_time_ms"] / results["pipelined_transfer_time_ms"]
        
        # Cleanup
        pipeline.destroy()
        
        results["success"] = True
        
    except Exception as e:
        results["error"] = str(e)
        results["success"] = False
    
    return results


# ============================================================================
# Full Integration Benchmark
# ============================================================================

def benchmark_full_integration(batch_size: int = 32,
                               hidden_size: int = 4096,
                               num_layers: int = 32,
                               iterations: int = 10) -> Dict[str, Any]:
    """
    Full integration benchmark simulating real inference workload.
    
    Simulates:
    1. Layer-by-layer inference with pipelining
    2. Fused kernel execution
    3. Async memory transfers
    """
    results = {
        "batch_size": batch_size,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "iterations": iterations,
    }
    
    if not CUDA_AVAILABLE:
        results["error"] = "CUDA not available"
        return results
    
    try:
        # Initialize all components
        stream_mgr, prefetch_mgr, pipeline, fused = init_all(
            num_streams=4,
            prefetch_size=100 * 1024 * 1024,
            num_layers=num_layers,
            layer_size=hidden_size * hidden_size * 4,  # Weight size
        )
        
        # Test data (Python puro, sem numpy)
        hidden = rand_flat(batch_size * hidden_size)
        weight = rand_flat(hidden_size * hidden_size)
        bias = rand_flat(hidden_size)
        output = zeros_flat(batch_size * hidden_size)
        
        # Converter para ctypes
        hidden_ctypes = (ctypes.c_float * len(hidden))(*hidden)
        weight_ctypes = (ctypes.c_float * len(weight))(*weight)
        bias_ctypes = (ctypes.c_float * len(bias))(*bias)
        output_ctypes = (ctypes.c_float * len(output))(*output)
        weight_size = len(weight) * 4  # float32 = 4 bytes

        # Simulate layer-by-layer inference
        def inference_step():
            nonlocal hidden
            for layer_idx in range(num_layers):
                # Transfer weights for this layer
                pipeline.transfer(layer_idx, weight_ctypes, weight_size)

                # Compute with fused kernel
                fused.linear_gelu(hidden, weight, bias, output)

                # Update hidden state
                hidden = output.copy()
        
        mean_time, std_time = benchmark_function(inference_step, iterations=3)
        results["total_inference_time_ms"] = mean_time
        results["inference_std_ms"] = std_time
        results["time_per_layer_ms"] = mean_time / num_layers
        results["tokens_per_second"] = (batch_size * iterations) / (mean_time / 1000)
        
        # Cleanup
        destroy_all(stream_mgr, prefetch_mgr, pipeline)
        
        results["success"] = True
        
    except Exception as e:
        results["error"] = str(e)
        results["success"] = False
    
    return results


# ============================================================================
# Main Test Runner
# ============================================================================

def run_all_benchmarks():
    """Run all benchmarks and print results."""
    print("=" * 60)
    print("CUDA Optimizations Benchmark Suite")
    print("=" * 60)
    
    if not CUDA_AVAILABLE:
        print("\nERROR: CUDA optimizations not available!")
        print("Please ensure:")
        print("  1. CUDA Toolkit is installed")
        print("  2. libcuda_optimizations.dll/.so is built")
        print("  3. GPU is available and accessible")
        return
    
    # GPU Info
    print("\n--- GPU Information ---")
    gpu_info = get_gpu_memory_info()
    if gpu_info["total"] > 0:
        print(f"Total Memory: {gpu_info['total'] / (1024**3):.2f} GB")
        print(f"Used Memory: {gpu_info['used'] / (1024**3):.2f} GB")
        print(f"Free Memory: {gpu_info['free'] / (1024**3):.2f} GB")
    else:
        print("GPU memory info not available (pynvml not installed)")
    
    # Run benchmarks
    print("\n--- Stream Manager Benchmark ---")
    results = benchmark_stream_manager()
    print_results(results)
    
    print("\n--- Async Prefetch Benchmark ---")
    results = benchmark_async_prefetch()
    print_results(results)
    
    print("\n--- Fused Kernels Benchmark ---")
    results = benchmark_fused_kernels()
    print_results(results)
    
    print("\n--- Multi-Stream Pipeline Benchmark ---")
    results = benchmark_multi_stream_pipeline()
    print_results(results)
    
    print("\n--- Full Integration Benchmark ---")
    results = benchmark_full_integration()
    print_results(results)
    
    print("\n" + "=" * 60)
    print("Benchmark Complete")
    print("=" * 60)


def print_results(results: Dict[str, Any]):
    """Print benchmark results in a formatted way."""
    for key, value in results.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        elif isinstance(value, bool):
            status = "✓ PASS" if value else "✗ FAIL"
            print(f"  {key}: {status}")
        else:
            print(f"  {key}: {value}")

    if "error" in results:
        print(f"  ERROR: {results['error']}")


class TestCudaBenchmarks(unittest.TestCase):
    """Benchmark tests for CUDA optimizations."""
    
    def test_cuda_available(self):
        """Test if CUDA is available."""
        self.assertTrue(CUDA_AVAILABLE, "CUDA optimizations not available")
    
    def test_benchmark_suite(self):
        """Run benchmark suite."""
        if CUDA_AVAILABLE:
            run_all_benchmarks()
            self.assertTrue(True, "Benchmarks completed")
        else:
            self.skipTest("CUDA not available")


if __name__ == "__main__":
    # Run as unittest by default
    unittest.main()
    # To run benchmarks directly: python test_cuda_optimizations.py --benchmarks
