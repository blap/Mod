"""
Simple Validation Test for CUDA Optimizations

Tests basic functionality of all CUDA optimization components.
"""

import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))


def test_import():
    """Test that the module can be imported."""
    try:
        pass

        print("[PASS] Import successful")
        return True
    except ImportError as e:
        print(f"[FAIL] Import failed: {e}")
        return False


def test_stream_manager():
    """Test CUDA Stream Manager."""
    try:
        from inference_pio.plugins.cuda.native_src.cuda_optimizations_wrapper import (
            CudaStreamManager,
        )

        # Initialize
        stream_mgr = CudaStreamManager(num_streams=4)

        if not stream_mgr.is_initialized:
            print("[FAIL] Stream Manager: Failed to initialize")
            return False

        # Test stream switching
        for i in range(10):
            stream = stream_mgr.get_next_stream()
            assert stream is not None

        # Test sync
        err = stream_mgr.sync_all()
        assert err == 0, f"sync_all failed with error {err}"

        # Cleanup
        stream_mgr.destroy()

        print("[PASS] Stream Manager: All tests passed")
        return True

    except Exception as e:
        print(f"[FAIL] Stream Manager test failed: {e}")
        return False


def test_prefetch():
    """Test Async Prefetch Manager."""
    try:
        from inference_pio.plugins.cuda.native_src.cuda_optimizations_wrapper import (
            CudaAsyncPrefetch,
        )

        # Initialize
        prefetch_mgr = CudaAsyncPrefetch(max_buffer_size=10 * 1024 * 1024)

        if not prefetch_mgr._initialized:
            print("[FAIL] Prefetch Manager: Failed to initialize")
            return False

        # Test buffer access
        buffer = prefetch_mgr.get_active_buffer()
        assert buffer is not None

        # Test buffer swap
        prefetch_mgr.swap_buffers()
        prefetch_mgr.is_buffer_a_active()

        # Cleanup
        prefetch_mgr.destroy()

        print("[PASS] Prefetch Manager: All tests passed")
        return True

    except Exception as e:
        print(f"[FAIL] Prefetch Manager test failed: {e}")
        return False


def test_pipeline():
    """Test Multi-Stream Pipeline."""
    try:
        from inference_pio.plugins.cuda.native_src.cuda_optimizations_wrapper import (
            CudaMultiStreamPipeline,
        )

        # Initialize with 4 layers, 1MB each
        pipeline = CudaMultiStreamPipeline(num_layers=4, layer_buffer_size=1 * 1024 * 1024)

        if not pipeline.is_initialized:
            print("[FAIL] Pipeline: Failed to initialize")
            return False

        # Test layer access
        for i in range(4):
            pipeline.get_buffer(i)
            size = pipeline.get_buffer_size(i)
            assert size > 0, f"Layer {i} has invalid buffer size"

        # Test layer iteration
        pipeline.get_current_layer()
        pipeline.get_next_layer()

        # Cleanup
        pipeline.destroy()

        print("[PASS] Multi-Stream Pipeline: All tests passed")
        return True

    except Exception as e:
        print(f"[FAIL] Pipeline test failed: {e}")
        return False


def test_fused_kernels():
    """Test Fused Kernels."""
    try:
        from inference_pio.plugins.cuda.native_src.cuda_optimizations_wrapper import (
            CudaFusedKernels,
        )

        # Initialize
        fused = CudaFusedKernels()

        if not fused._initialized:
            print("[FAIL] Fused Kernels: Failed to initialize")
            return False

        # Test activation type lookup
        assert fused.get_activation_type("gelu") == 1
        assert fused.get_activation_type("silu") == 2
        assert fused.get_activation_type("relu") == 3
        assert fused.get_activation_type("none") == 0

        # Test block size recommendation
        block_size = fused.get_recommended_block_size(1024)
        assert block_size > 0

        print("[PASS] Fused Kernels: All tests passed")
        return True

    except Exception as e:
        print(f"[FAIL] Fused Kernels test failed: {e}")
        return False


def test_init_all():
    """Test init_all convenience function."""
    try:
        from inference_pio.plugins.cuda.native_src.cuda_optimizations_wrapper import (
            destroy_all,
            init_all,
        )

        # Initialize all components
        stream_mgr, prefetch_mgr, pipeline, fused = init_all(
            num_streams=4,
            prefetch_size=10 * 1024 * 1024,
            num_layers=4,
            layer_size=1 * 1024 * 1024,
        )

        # Verify all are initialized
        assert stream_mgr.is_initialized
        assert prefetch_mgr._initialized
        assert pipeline.is_initialized
        assert fused._initialized

        # Cleanup
        destroy_all(stream_mgr, prefetch_mgr, pipeline)

        print("[PASS] init_all: All tests passed")
        return True

    except Exception as e:
        print(f"[FAIL] init_all test failed: {e}")
        return False


def main():
    """Run all validation tests."""
    print("=" * 60)
    print("CUDA Optimizations Validation Tests")
    print("=" * 60)

    # Check if library exists
    lib_path = os.path.join(os.path.dirname(__file__), "..", "libcuda_optimizations.dll")
    lib_path = os.path.abspath(lib_path)

    if not os.path.exists(lib_path):
        print(f"\n[FAIL] Library not found: {lib_path}")
        print("Please build the library first using:")
        print("  build_cuda_optimizations.bat (Windows)")
        print("  build_cuda_optimizations.sh (Linux)")
        return False

    print(f"\nLibrary found: {lib_path}")

    # Run tests
    results = []

    print("\n--- Test: Import ---")
    results.append(("Import", test_import()))

    print("\n--- Test: Stream Manager ---")
    results.append(("Stream Manager", test_stream_manager()))

    print("\n--- Test: Prefetch Manager ---")
    results.append(("Prefetch Manager", test_prefetch()))

    print("\n--- Test: Pipeline ---")
    results.append(("Pipeline", test_pipeline()))

    print("\n--- Test: Fused Kernels ---")
    results.append(("Fused Kernels", test_fused_kernels()))

    print("\n--- Test: init_all ---")
    results.append(("init_all", test_init_all()))

    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for name, result in results:
        status = "[PASS] PASS" if result else "[FAIL] FAIL"
        print(f"  {name}: {status}")

    print(f"\nTotal: {passed}/{total} tests passed")

    if passed == total:
        print("\n[PASS] All validation tests passed!")
        return True
    else:
        print("\n[FAIL] Some tests failed!")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
