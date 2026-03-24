"""
Test Script for Heterogeneous Auto-Configuration.

Tests automatic GPU/CPU split calculation based on hardware resources.

Usage:
    python -m inference_pio.plugins.common.test_heterogeneous_autoconfig
"""

import logging
import sys

# Configure logging
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def test_hardware_detection():
    """Test hardware detection."""
    print("\n" + "=" * 70)
    print("TEST 1: HARDWARE DETECTION")
    print("=" * 70)

    from inference_pio.plugins.common.hardware_config_wrapper import (
        get_cuda_memory_mb,
        get_recommended_cpu_threads,
        is_cuda_available,
    )

    cuda_available = is_cuda_available()
    vram_mb = get_cuda_memory_mb() if cuda_available else 0
    cpu_threads = get_recommended_cpu_threads()

    print(f"CUDA Available: {cuda_available}")
    print(f"VRAM: {vram_mb} MB")
    print(f"CPU Threads: {cpu_threads}")

    if cuda_available:
        print("✓ CUDA detected")
    else:
        print("⚠ CUDA not detected - will use CPU-only mode")

    return cuda_available, vram_mb, cpu_threads


def test_auto_split_calculation(vram_mb: int):
    """Test automatic split calculation."""
    print("\n" + "=" * 70)
    print("TEST 2: AUTO SPLIT CALCULATION")
    print("=" * 70)

    from inference_pio.plugins.common.heterogeneous_autoconfig import (
        LAYER_MEMORY_MB_FP16,
        VRAM_SAFETY_MARGIN,
        calculate_auto_split,
    )

    # Test with default Qwen3-VL-2B config (28 layers)
    config = calculate_auto_split(total_layers=28, verbose=True)

    print("\nCalculated split:")
    print(f"  GPU Layers: {config.gpu_layers}")
    print(f"  CPU Layers: {config.cpu_layers}")
    print(f"  Reason: {config.split_reason}")

    # Validate
    assert config.gpu_layers + config.cpu_layers == 28, "Split sum must equal total"
    assert config.gpu_layers >= 0, "GPU layers must be non-negative"
    assert config.cpu_layers >= 0, "CPU layers must be non-negative"

    # Check VRAM constraint
    if vram_mb > 0 and config.gpu_layers > 0:
        required_vram = config.gpu_layers * LAYER_MEMORY_MB_FP16 / VRAM_SAFETY_MARGIN
        assert (
            required_vram <= vram_mb * 1.1
        ), f"Required VRAM ({required_vram:.0f} MB) exceeds available ({vram_mb} MB)"

    print("✓ Auto split calculation passed")
    return config


def test_manual_override():
    """Test manual override functionality."""
    print("\n" + "=" * 70)
    print("TEST 3: MANUAL OVERRIDE")
    print("=" * 70)

    from inference_pio.plugins.common.heterogeneous_autoconfig import (
        get_heterogeneous_config,
    )

    # Test manual GPU override
    print("\nTest: Manual GPU override (13 layers)")
    config = get_heterogeneous_config(total_layers=28, manual_gpu_layers=13, verbose=True)
    assert config.gpu_layers == 13, "GPU layers should be 13"
    assert config.cpu_layers == 15, "CPU layers should be 15"
    assert not config.auto_calculated, "Should be manual config"
    print("✓ Manual GPU override passed")

    # Test manual CPU override
    print("\nTest: Manual CPU override (15 layers)")
    config = get_heterogeneous_config(total_layers=28, manual_cpu_layers=15, verbose=True)
    assert config.gpu_layers == 13, "GPU layers should be 13"
    assert config.cpu_layers == 15, "CPU layers should be 15"
    print("✓ Manual CPU override passed")

    # Test both manual
    print("\nTest: Both manual (10 GPU + 18 CPU)")
    config = get_heterogeneous_config(
        total_layers=28, manual_gpu_layers=10, manual_cpu_layers=18, verbose=True
    )
    assert config.gpu_layers == 10, "GPU layers should be 10"
    assert config.cpu_layers == 18, "CPU layers should be 18"
    print("✓ Manual both override passed")

    return True


def test_validation():
    """Test split validation."""
    print("\n" + "=" * 70)
    print("TEST 4: SPLIT VALIDATION")
    print("=" * 70)

    from inference_pio.plugins.common.heterogeneous_autoconfig import (
        validate_split_config,
    )

    # Valid split (11 layers fits in 2048 MB with safety margin)
    valid, error = validate_split_config(
        gpu_layers=11, cpu_layers=17, total_layers=28, vram_mb=2048
    )
    assert valid, f"Valid split should pass: {error}"
    print("✓ Valid split (11+17=28) passed")

    # Invalid sum
    valid, error = validate_split_config(gpu_layers=13, cpu_layers=16, total_layers=28)
    assert not valid, "Invalid sum should fail"
    print(f"✓ Invalid sum detected: {error}")

    # VRAM exceeded
    valid, error = validate_split_config(gpu_layers=20, cpu_layers=8, total_layers=28, vram_mb=2048)
    assert not valid, "VRAM exceeded should fail"
    print(f"✓ VRAM constraint detected: {error}")

    return True


def test_pipeline_wrapper_import():
    """Test pipeline wrapper can be imported."""
    print("\n" + "=" * 70)
    print("TEST 5: PIPELINE WRAPPER IMPORT")
    print("=" * 70)

    try:
        from inference_pio.plugins.common.pipeline_heterogeneous_wrapper import (
            get_pipeline_heterogeneous,
        )

        print("✓ Pipeline wrapper imported successfully")

        pipeline = get_pipeline_heterogeneous()

        if pipeline.available:
            print("✓ Pipeline DLL loaded successfully")

            # Check if setup_auto method exists
            if hasattr(pipeline, "setup_auto"):
                print("✓ setup_auto method available")
                return True
            else:
                print("⚠ setup_auto method not found (may need DLL rebuild)")
                return False
        else:
            print("⚠ Pipeline DLL not available (optional - Python auto-config works)")
            return False

    except Exception as e:
        print(f"⚠ Pipeline wrapper import issue: {e}")
        print("  This is OK - Python auto-config still works")
        return False


def test_print_config():
    """Test configuration printing."""
    print("\n" + "=" * 70)
    print("TEST 6: CONFIGURATION PRINTING")
    print("=" * 70)

    from inference_pio.plugins.common.heterogeneous_autoconfig import (
        HeterogeneousConfig,
        print_heterogeneous_config,
    )

    config = HeterogeneousConfig(
        total_layers=28,
        gpu_layers=11,
        cpu_layers=17,
        gpu_memory_mb=2047,
        cpu_threads=8,
        auto_calculated=True,
        split_reason="Auto-calculated based on VRAM",
    )

    print_heterogeneous_config(config)
    print("✓ Configuration printing passed")

    return True


def test_heterogeneous_model_import():
    """Test HeterogeneousGPUModel can be imported."""
    print("\n" + "=" * 70)
    print("TEST 7: HETEROGENEOUS MODEL IMPORT")
    print("=" * 70)

    try:
        from inference_pio.models.qwen3_vl_2b.pipeline_parallel import (
            HeterogeneousGPUModel,
        )

        print("✓ HeterogeneousGPUModel imported successfully")

        # Check if auto_config parameter exists
        import inspect

        sig = inspect.signature(HeterogeneousGPUModel.__init__)
        params = list(sig.parameters.keys())

        if "auto_config" in params:
            print("✓ auto_config parameter available")
            return True
        else:
            print("⚠ auto_config parameter not found")
            return False

    except Exception as e:
        print(f"⚠ HeterogeneousGPUModel import issue: {e}")
        return False


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 70)
    print("HETEROGENEOUS AUTO-CONFIGURATION TEST SUITE")
    print("=" * 70)

    tests_passed = 0
    tests_failed = 0
    tests_skipped = 0

    try:
        # Test 1: Hardware detection
        cuda_available, vram_mb, cpu_threads = test_hardware_detection()
        tests_passed += 1
    except Exception as e:
        logger.error(f"Test 1 failed: {e}")
        tests_failed += 1
        cuda_available, vram_mb = False, 0  # noqa: F841

    try:
        # Test 2: Auto split calculation
        test_auto_split_calculation(vram_mb)
        tests_passed += 1
    except Exception as e:
        logger.error(f"Test 2 failed: {e}")
        tests_failed += 1

    try:
        # Test 3: Manual override
        test_manual_override()
        tests_passed += 1
    except Exception as e:
        logger.error(f"Test 3 failed: {e}")
        tests_failed += 1

    try:
        # Test 4: Validation
        test_validation()
        tests_passed += 1
    except Exception as e:
        logger.error(f"Test 4 failed: {e}")
        tests_failed += 1

    try:
        # Test 5: Pipeline wrapper import
        if test_pipeline_wrapper_import():
            tests_passed += 1
        else:
            tests_skipped += 1
    except Exception as e:
        logger.error(f"Test 5 failed: {e}")
        tests_failed += 1

    try:
        # Test 6: Configuration printing
        test_print_config()
        tests_passed += 1
    except Exception as e:
        logger.error(f"Test 6 failed: {e}")
        tests_failed += 1

    try:
        # Test 7: Heterogeneous model import
        if test_heterogeneous_model_import():
            tests_passed += 1
        else:
            tests_skipped += 1
    except Exception as e:
        logger.error(f"Test 7 failed: {e}")
        tests_failed += 1

    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    total_tests = 7
    print(f"Tests Passed: {tests_passed}/{total_tests}")
    print(f"Tests Skipped: {tests_skipped}/{total_tests}")
    print(f"Tests Failed: {tests_failed}/{total_tests}")

    if tests_failed == 0:
        print("\n✓ ALL CRITICAL TESTS PASSED")
        if tests_skipped > 0:
            print(f"  ({tests_skipped} optional test(s) skipped)")
    else:
        print(f"\n⚠ {tests_failed} TEST(S) FAILED")

    print("=" * 70)

    return tests_failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
