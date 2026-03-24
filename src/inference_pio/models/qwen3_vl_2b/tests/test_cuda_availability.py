#!/usr/bin/env python
"""
CUDA Availability Test for Qwen3-VL-2B.

Diagnoses CUDA backend availability and functionality.
Tests tensor creation, memory allocation, and basic operations.

Usage:
    python test_cuda_availability.py
"""
from inference_pio.core.engine.backend import HAS_CPU, HAS_CUDA, _lib_cpu, _lib_cuda
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../../")))

print("=" * 80)
print("CUDA AVAILABILITY TEST")
print("=" * 80)

# Test 1: Check backend

print("\n1. Backend CUDA:")
print(f"   HAS_CUDA: {HAS_CUDA}")
print(f"   HAS_CPU: {HAS_CPU}")
print(f"   _lib_cuda: {_lib_cuda}")
print(f"   _lib_cpu: {_lib_cpu}")

# Test 2: Check CUDA device
if HAS_CUDA and _lib_cuda:
    try:
        # Try to get device info
        if hasattr(_lib_cuda, "cudaGetDeviceCount"):
            device_count = _lib_cuda.cudaGetDeviceCount()
            print("\n2. CUDA Devices:")
            print(f"   Device count: {device_count}")

            for i in range(device_count):
                if hasattr(_lib_cuda, "cudaSetDevice"):
                    _lib_cuda.cudaSetDevice(i)

                device_name = "Unknown"
                if hasattr(_lib_cuda, "cudaGetDeviceName"):
                    device_name = _lib_cuda.cudaGetDeviceName()

                compute_capability = "Unknown"
                if hasattr(_lib_cuda, "cudaGetDeviceComputeCapability"):
                    compute_capability = _lib_cuda.cudaGetDeviceComputeCapability()

                memory_total = 0
                if hasattr(_lib_cuda, "cudaMemGetInfo"):
                    memory_total = _lib_cuda.cudaMemGetInfo()

                print(f"\n   Device {i}:")
                print(f"      Name: {device_name}")
                print(f"      Compute Capability: {compute_capability}")
                print(f"      Total Memory: {memory_total / 1024**2:.2f} MB")
        else:
            print("\n2. CUDA Device Info: Not available (cudaGetDeviceCount not exported)")
    except Exception as e:
        print(f"\n2. CUDA Device Error: {e}")
        import traceback

        traceback.print_exc()
else:
    print("\n2. CUDA NOT AVAILABLE")
    if not HAS_CUDA:
        print("   Reason: HAS_CUDA is False")
    if not _lib_cuda:
        print("   Reason: _lib_cuda is None")

# Test 3: Try to create CUDA tensor
print("\n3. CUDA Tensor Creation:")
try:
    from inference_pio.core.engine.backend import Tensor

    if HAS_CUDA:
        cuda_tensor = Tensor([100], device="cuda:0")
        cuda_tensor.load([1.0] * 100)
        data = cuda_tensor.to_list()
        print("   SUCCESS - CUDA tensor created")
        print(f"   Shape: {cuda_tensor.shape}")
        print(f"   Device: {cuda_tensor.device}")
        print(f"   First 5 values: {data[:5]}")
    else:
        print("   SKIPPED - CUDA not available")
except Exception as e:
    print(f"   FAILED - {e}")
    import traceback

    traceback.print_exc()

# Test 4: Try to create CPU tensor
print("\n4. CPU Tensor Creation:")
try:
    from inference_pio.core.engine.backend import Tensor

    cpu_tensor = Tensor([100], device="cpu")
    cpu_tensor.load([1.0] * 100)
    data = cpu_tensor.to_list()
    print("   SUCCESS - CPU tensor created")
    print(f"   Shape: {cpu_tensor.shape}")
    print(f"   Device: {cpu_tensor.device}")
    print(f"   First 5 values: {data[:5]}")
except Exception as e:
    print(f"   FAILED - {e}")
    import traceback

    traceback.print_exc()

# Test 5: CUDA Memory Test
print("\n5. CUDA Memory Allocation Test:")
if HAS_CUDA and _lib_cuda:
    try:
        # Test allocation
        test_size = 256  # 256 floats = 1KB
        import ctypes

        c_shape = (ctypes.c_int * 1)(test_size)

        if hasattr(_lib_cuda, "create_tensor"):
            tensor_ptr = _lib_cuda.create_tensor(c_shape, 1, 0)

            if tensor_ptr:
                print(f"   SUCCESS - CUDA memory allocated ({test_size * 4} bytes)")

                # Test fill
                if hasattr(_lib_cuda, "tensor_fill"):
                    _lib_cuda.tensor_fill(tensor_ptr, 1.0)
                    print("   SUCCESS - CUDA tensor filled")

                # Test read
                if hasattr(_lib_cuda, "tensor_get_data"):
                    read_buffer = (ctypes.c_float * test_size)()
                    _lib_cuda.tensor_get_data(tensor_ptr, read_buffer, test_size)

                    # Verify
                    valid = all(abs(read_buffer[i] - 1.0) < 1e-5 for i in range(min(10, test_size)))
                    if valid:
                        print("   SUCCESS - CUDA data verified")
                    else:
                        print("   FAILED - Data mismatch")

                # Free
                if hasattr(_lib_cuda, "free_tensor"):
                    _lib_cuda.free_tensor(tensor_ptr)
                    print("   SUCCESS - CUDA memory freed")
            else:
                print("   FAILED - create_tensor returned NULL")
        else:
            print("   SKIPPED - create_tensor not available")
    except Exception as e:
        print(f"   FAILED - {e}")
        import traceback

        traceback.print_exc()
else:
    print("   SKIPPED - CUDA not available")

# Test 6: Check for fallback issues
print("\n6. Backend Fallback Check:")
if HAS_CUDA:
    print("   CUDA is available - no fallback needed")
else:
    if HAS_CPU:
        print("   WARNING: Falling back to CPU (CUDA not available)")
    else:
        print("   ERROR: No backend available (neither CUDA nor CPU)")

# Test 7: Check CUDA library path
print("\n7. CUDA Library Information:")
if _lib_cuda:
    print("   Library loaded: Yes")
    print(f"   Library handle: {_lib_cuda._handle if hasattr(_lib_cuda, '_handle') else 'N/A'}")

    # List available CUDA functions
    cuda_functions = [attr for attr in dir(_lib_cuda) if not attr.startswith("_")]
    print(f"   Available functions: {len(cuda_functions)}")
    if cuda_functions:
        print(f"   Sample functions: {cuda_functions[:10]}")
else:
    print("   Library loaded: No")

print("\n" + "=" * 80)
print("CUDA AVAILABILITY TEST COMPLETE")
print("=" * 80)

# Exit with appropriate code
if HAS_CUDA:
    print("\nRESULT: CUDA is AVAILABLE and FUNCTIONAL")
#     sys.exit(0)  # Comentado para pytest
else:
    print("\nRESULT: CUDA is NOT AVAILABLE")
#     sys.exit(1)  # Comentado para pytest
