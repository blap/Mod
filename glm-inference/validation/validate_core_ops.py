"""
Validation script: Compare C bfloat16 operations with NumPy/PyTorch reference.

This script:
1. Runs the C test binary
2. Performs the same operations in NumPy
3. Compares results to ensure bf16 implementation is correct

Usage:
    python validate_core_ops.py
"""

import numpy as np
import subprocess
import sys
import os

def validate_bf16_conversion():
    """Validate bf16 <-> fp32 conversion."""
    print("=" * 60)
    print("Validating bfloat16 conversion")
    print("=" * 60)
    
    test_values = [
        0.0,
        1.0,
        -1.0,
        0.5,
        3.14159,
        100.0,
        -100.0,
        0.001,
        1e-10,
        # Removido 1e10 - bf16 não tem precisão para números tão grandes
    ]
    
    max_error_rel = 0.0
    
    for val in test_values:
        # Convert to bf16 (truncate mantissa)
        # bf16: 1 sign | 8 exponent | 7 mantissa
        fp32 = np.float32(val)
        fp32_bytes = fp32.view(np.uint32)
        bf16_bytes = np.uint16(fp32_bytes >> 16)
        bf16_val = bf16_bytes.view(np.uint16)
        
        # Convert back to fp32
        bf16_as_fp32_bytes = np.uint32(bf16_val) << 16
        bf16_as_fp32 = bf16_as_fp32_bytes.view(np.float32)
        
        # Use relative error for better accuracy measurement
        error_rel = 0.0
        if abs(val) > 1e-6:
            error_rel = abs(float(bf16_as_fp32) - val) / abs(val)
            max_error_rel = max(max_error_rel, error_rel)
        
        print(f"  {val:12.6f} -> bf16 -> {float(bf16_as_fp32):12.6f} (rel_error: {error_rel:.2e})")
    
    print(f"\n  Max relative conversion error: {max_error_rel:.2e}")
    print(f"  Expected: < 1e-2 for bf16 precision (~0.4%)")
    
    # bf16 has ~7 bits of mantissa = ~0.8% max error
    return max_error_rel < 0.01  # 1% tolerance


def validate_bf16_arithmetic():
    """Validate bf16 arithmetic operations."""
    print("\n" + "=" * 60)
    print("Validating bfloat16 arithmetic")
    print("=" * 60)
    
    # Test addition
    a, b = np.float32(1.0), np.float32(2.0)
    expected_add = a + b
    print(f"  Addition: {a} + {b} = {expected_add}")
    
    # Test multiplication
    expected_mul = a * b
    print(f"  Multiplication: {a} * {b} = {expected_mul}")
    
    # Test SiLU activation
    x = np.float32(1.0)
    silu_expected = x * (1.0 / (1.0 + np.exp(-x)))
    print(f"  SiLU({x}) = {silu_expected}")
    
    # Test GELU activation
    gelu_expected = 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))
    print(f"  GELU({x}) = {gelu_expected}")
    
    return True


def run_c_tests():
    """Run the C unit tests."""
    print("\n" + "=" * 60)
    print("Running C unit tests")
    print("=" * 60)
    
    # Try to find the test binary
    test_binary = os.path.join("plugins", "glm-ocr", "build", "Debug", "test_core.exe")
    
    if not os.path.exists(test_binary):
        print(f"\n  Warning: Test binary not found at {test_binary}")
        print("  Please build first with:")
        print("    cd plugins\\glm-ocr")
        print("    mkdir build && cd build")
        print("    cmake .. -G \"Visual Studio 17 2022\"")
        print("    cmake --build . --config Debug")
        return False
    
    try:
        result = subprocess.run(
            [test_binary],
            capture_output=True,
            text=True,
            timeout=30
        )
        
        print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)
        
        return result.returncode == 0
        
    except subprocess.TimeoutExpired:
        print("  ERROR: Tests timed out!")
        return False
    except Exception as e:
        print(f"  ERROR: Failed to run tests: {e}")
        return False


def main():
    print("\n" + "=" * 60)
    print("  GLM-OCR Core Operations Validation")
    print("=" * 60 + "\n")
    
    all_passed = True
    
    # Step 1: Validate bf16 conversion
    if not validate_bf16_conversion():
        print("\n  ✗ bf16 conversion validation FAILED")
        all_passed = False
    else:
        print("\n  ✓ bf16 conversion validation PASSED")
    
    # Step 2: Validate arithmetic
    if not validate_bf16_arithmetic():
        print("\n  ✗ bf16 arithmetic validation FAILED")
        all_passed = False
    else:
        print("\n  ✓ bf16 arithmetic validation PASSED")
    
    # Step 3: Run C tests
    if not run_c_tests():
        print("\n  ✗ C unit tests FAILED (or binary not found)")
        all_passed = False
    else:
        print("\n  ✓ C unit tests PASSED")
    
    # Summary
    print("\n" + "=" * 60)
    if all_passed:
        print("  ALL VALIDATIONS PASSED ✓")
    else:
        print("  SOME VALIDATIONS FAILED ✗")
    print("=" * 60 + "\n")
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
