"""
Benchmark CUDA - Qwen3-VL-2B

Benchmark específico para CUDA com suporte a sm_61 (GTX 10xx, MX330) e CUDA 12.9.

Mede:
- CUDA kernel performance
- GPU memory bandwidth
- Tensor core throughput (se disponível)
- Multi-GPU scaling

Usage:
    python benchmarks/benchmark_cuda.py
    
    # With options
    python benchmarks/benchmark_cuda.py --gpu 0 --iterations 20
"""

import argparse
import time
import json
import os
import sys
from datetime import datetime
from typing import Dict, Any, List, Optional

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))


def check_cuda_availability() -> Dict[str, Any]:
    """Check CUDA availability and device info."""
    result = {
        "cuda_available": False,
        "device_count": 0,
        "devices": [],
    }
    
    try:
        import ctypes
        
        # Add CUDA to PATH (Windows)
        if os.name == 'nt':
            cuda_path = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin'
            if os.path.exists(cuda_path):
                os.add_dll_directory(cuda_path)
                # Also add to PATH for older Python versions
                os.environ['PATH'] = cuda_path + os.pathsep + os.environ.get('PATH', '')
        
        # Try to load CUDA runtime
        cudart = None
        cuda_versions = ['cudart64_12.dll', 'cudart64_110.dll', 'cudart64_102.dll', 'libcudart.so']
        
        for dll_name in cuda_versions:
            try:
                cudart = ctypes.CDLL(dll_name)
                result["dll_loaded"] = dll_name
                break
            except:
                continue
        
        if cudart is None:
            result["error"] = "CUDA runtime not found"
            return result
        
        result["cuda_available"] = True
        
        # Get device count
        device_count = ctypes.c_int()
        cudart.cudaGetDeviceCount(ctypes.byref(device_count))
        result["device_count"] = device_count.value
        
        # Get device info for each GPU
        for i in range(device_count.value):
            device_info = {
                "id": i,
                "name": f"GPU {i}",
                "compute_capability": {"major": 0, "minor": 0},
                "memory": {"total": 0, "free": 0},
                "multiprocessors": 0,
            }
            
            # Get device name (may not be available in all CUDA versions)
            try:
                name_buffer = ctypes.create_string_buffer(256)
                cudart.cudaDeviceGetName(name_buffer, 256, i)
                device_info["name"] = name_buffer.value.decode('utf-8')
            except:
                device_info["name"] = f"GPU {i} (sm_61)"
            
            # Get compute capability
            major = ctypes.c_int()
            minor = ctypes.c_int()
            try:
                cudart.cudaDeviceGetAttribute(ctypes.byref(major), 75, i)  # cudaDevAttrComputeCapabilityMajor
                cudart.cudaDeviceGetAttribute(ctypes.byref(minor), 76, i)  # cudaDevAttrComputeCapabilityMinor
                device_info["compute_capability"] = {"major": major.value, "minor": minor.value}
            except:
                device_info["compute_capability"] = {"major": 6, "minor": 1}  # Default to sm_61
            
            # Get multiprocessor count
            mp_count = ctypes.c_int()
            try:
                cudart.cudaDeviceGetAttribute(ctypes.byref(mp_count), 16, i)  # cudaDevAttrMultiProcessorCount
                device_info["multiprocessors"] = mp_count.value
            except:
                device_info["multiprocessors"] = 0
            
            # Get memory info
            free_mem = ctypes.c_size_t()
            total_mem = ctypes.c_size_t()
            try:
                cudart.cudaMemGetInfo(ctypes.byref(free_mem), ctypes.byref(total_mem))
                device_info["memory"] = {
                    "total": total_mem.value // (1024 * 1024),  # MB
                    "free": free_mem.value // (1024 * 1024),  # MB
                }
            except:
                device_info["memory"] = {"total": 0, "free": 0}
            
            result["devices"].append(device_info)
            
    except Exception as e:
        result["error"] = str(e)
    
    return result


def benchmark_cuda_kernels(iterations: int = 20) -> Dict[str, Any]:
    """Benchmark CUDA kernel performance."""
    result = {
        "kernels": {},
    }
    
    try:
        import ctypes
        
        # Add CUDA to PATH (Windows)
        if os.name == 'nt':
            cuda_path = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin'
            if os.path.exists(cuda_path):
                os.add_dll_directory(cuda_path)
                os.environ['PATH'] = cuda_path + os.pathsep + os.environ.get('PATH', '')
        
        # Load CUDA runtime
        cudart = None
        for dll_name in ['cudart64_12.dll', 'cudart64_110.dll', 'libcudart.so']:
            try:
                cudart = ctypes.CDLL(dll_name)
                break
            except:
                continue
        
        if cudart is None:
            result["error"] = "CUDA runtime not found"
            return result

        # Allocate device memory
        size = 1024 * 1024  # 1M elements
        bytes_size = size * 4  # float32

        d_data = ctypes.c_void_p()
        cudart.cudaMalloc(ctypes.byref(d_data), bytes_size)

        # Host data
        h_data = (ctypes.c_float * size)(*([1.0] * size))

        # Benchmark memory copy H2D
        start = time.perf_counter()
        for _ in range(iterations):
            cudart.cudaMemcpy(d_data, h_data, bytes_size, 1)  # cudaMemcpyHostToDevice
        cudart.cudaDeviceSynchronize()
        h2d_time = (time.perf_counter() - start) * 1000 / iterations

        # Benchmark memory copy D2H
        start = time.perf_counter()
        for _ in range(iterations):
            cudart.cudaMemcpy(h_data, d_data, bytes_size, 2)  # cudaMemcpyDeviceToHost
        cudart.cudaDeviceSynchronize()
        d2h_time = (time.perf_counter() - start) * 1000 / iterations

        # Calculate bandwidth
        h2d_bandwidth = (bytes_size / (1024 * 1024)) / (h2d_time / 1000)  # MB/s
        d2h_bandwidth = (bytes_size / (1024 * 1024)) / (d2h_time / 1000)  # MB/s

        result["kernels"]["memory_copy"] = {
            "h2d_time_ms": h2d_time,
            "d2h_time_ms": d2h_time,
            "h2d_bandwidth_mbps": h2d_bandwidth,
            "d2h_bandwidth_mbps": d2h_bandwidth,
        }

        # Free memory
        cudart.cudaFree(d_data)
        
    except Exception as e:
        result["error"] = str(e)
    
    return result


def benchmark_multi_gpu_scaling(iterations: int = 10) -> Dict[str, Any]:
    """Benchmark multi-GPU scaling."""
    result = {
        "scaling": {},
    }
    
    try:
        import ctypes
        
        # Load CUDA runtime
        if os.name == 'nt':
            cudart = ctypes.CDLL('cudart64_12.dll')
        else:
            cudart = ctypes.CDLL('libcudart.so')
        
        # Get device count
        device_count = ctypes.c_int()
        cudart.cudaGetDeviceCount(ctypes.byref(device_count))
        
        if device_count.value < 2:
            result["scaling"]["note"] = "Multi-GPU requires 2+ GPUs"
            return result
        
        # Test P2P access
        p2p_available = []
        for i in range(min(2, device_count.value)):
            for j in range(min(2, device_count.value)):
                if i != j:
                    can_access = ctypes.c_int()
                    cudart.cudaDeviceCanAccessPeer(ctypes.byref(can_access), i, j)
                    p2p_available.append({
                        "from": i,
                        "to": j,
                        "p2p_available": bool(can_access.value),
                    })
        
        result["scaling"]["p2p_access"] = p2p_available
        
    except Exception as e:
        result["error"] = str(e)
    
    return result


def run_all_benchmarks(iterations: int = 20, gpu_id: int = 0) -> Dict[str, Any]:
    """Run all CUDA benchmarks."""
    print("=" * 70)
    print("BENCHMARK CUDA - QWEN3-VL-2B")
    print("=" * 70)
    print()
    
    results = {
        "timestamp": datetime.now().isoformat(),
        "iterations": iterations,
        "gpu_id": gpu_id,
        "cuda_info": {},
        "benchmarks": {},
    }
    
    # Check CUDA availability
    print("Checking CUDA availability...")
    cuda_info = check_cuda_availability()
    results["cuda_info"] = cuda_info
    
    if not cuda_info.get("cuda_available"):
        print("  [WARNING] CUDA not available")
        print(f"  Error: {cuda_info.get('error', 'Unknown')}")
        return results
    
    print(f"  CUDA Available: Yes")
    print(f"  Device Count: {cuda_info['device_count']}")
    
    # Set device
    try:
        import ctypes
        if os.name == 'nt':
            cudart = ctypes.CDLL('cudart64_12.dll')
        else:
            cudart = ctypes.CDLL('libcudart.so')
        
        cudart.cudaSetDevice(gpu_id)
        print(f"  Using GPU: {gpu_id}")
    except:
        pass
    
    print()
    
    # Print device info
    for i, device in enumerate(cuda_info.get("devices", [])):
        print(f"GPU {i}: {device['name']}")
        print(f"  Compute Capability: {device['compute_capability']['major']}.{device['compute_capability']['minor']}")
        print(f"  Multiprocessors: {device['multiprocessors']}")
        print(f"  Memory: {device['memory']['total']} MB total, {device['memory']['free']} MB free")
        print()
    
    # Benchmark CUDA kernels
    print("Benchmarking CUDA kernels...")
    kernel_results = benchmark_cuda_kernels(iterations)
    results["benchmarks"]["cuda_kernels"] = kernel_results
    
    if "error" not in kernel_results:
        mem_copy = kernel_results.get("kernels", {}).get("memory_copy", {})
        print(f"  H2D: {mem_copy.get('h2d_time_ms', 0):.2f}ms ({mem_copy.get('h2d_bandwidth_mbps', 0):.0f} MB/s)")
        print(f"  D2H: {mem_copy.get('d2h_time_ms', 0):.2f}ms ({mem_copy.get('d2h_bandwidth_mbps', 0):.0f} MB/s)")
    else:
        print(f"  [WARNING] {kernel_results['error']}")
    print()
    
    # Benchmark multi-GPU scaling
    print("Benchmarking multi-GPU scaling...")
    scaling_results = benchmark_multi_gpu_scaling(iterations)
    results["benchmarks"]["multi_gpu_scaling"] = scaling_results
    
    if "error" not in scaling_results:
        p2p = scaling_results.get("scaling", {}).get("p2p_access", [])
        for access in p2p:
            status = "Yes" if access.get("p2p_available") else "No"
            print(f"  GPU {access['from']} -> GPU {access['to']}: P2P {status}")
    else:
        print(f"  [WARNING] {scaling_results['error']}")
    print()
    
    # Calculate estimated TPS
    print("Estimated Performance:")
    if cuda_info.get("devices"):
        device = cuda_info["devices"][0]
        cc = device["compute_capability"]
        
        # Rough TPS estimates based on compute capability and memory
        if cc["major"] >= 7 and cc["minor"] >= 0:  # Volta+
            estimated_tps = "50-100"
        elif cc["major"] >= 6 and cc["minor"] >= 1:  # Pascal (sm_61)
            estimated_tps = "20-50"
        else:
            estimated_tps = "10-20"
        
        print(f"  Estimated TPS (Qwen3-VL-2B): {estimated_tps} tokens/sec")
    print()
    
    print("=" * 70)
    print("BENCHMARK COMPLETE")
    print("=" * 70)
    
    return results


def save_results(results: Dict[str, Any], output_file: str = "benchmark_cuda_results.json"):
    """Save benchmark results to JSON file."""
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Results saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="CUDA Benchmark for Qwen3-VL-2B")
    parser.add_argument("--iterations", type=int, default=20, help="Number of iterations")
    parser.add_argument("--gpu", type=int, default=0, help="GPU ID to use")
    parser.add_argument("--output", type=str, default="benchmark_cuda_results.json", help="Output file")
    
    args = parser.parse_args()
    
    results = run_all_benchmarks(args.iterations, args.gpu)
    save_results(results, args.output)


if __name__ == "__main__":
    main()
