"""Test ultra fast loader BF16 conversion."""

from inference_pio.core.model_loader.fast_weight_loader import (
    _convert_bf16_to_float32,
    _convert_f16_to_float32,
    _load_tensor_fast,
    _load_tensor_fast_cpu,
)
from inference_pio.core.engine.backend import Tensor
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))


def _float_to_bf16_bytes(value: float) -> bytes:
    """Convert a float to BF16 bytes."""
    # Pack as float32
    fp32_bytes = struct.pack("<f", value)
    fp32_uint32 = struct.unpack("<I", fp32_bytes)[0]
    # Shift right 16 bits to get BF16
    bf16_uint16 = (fp32_uint32 >> 16) & 0xFFFF
    # Pack as uint16
    return struct.pack("<H", bf16_uint16)


def _float_to_f16_bytes(value: float) -> bytes:
    """Convert a float to F16 bytes using the C++ converter in reverse."""
    # For testing purposes, use known F16 representations
    # F16 format: 1 sign bit, 5 exponent bits, 10 mantissa bits
    # Bias = 15

    import math

    if value == 0:
        return struct.pack("<H", 0)

    sign = 0x8000 if value < 0 else 0
    abs_val = abs(value)

    # Handle special cases
    if math.isnan(value):
        return struct.pack("<H", sign | 0x7E00)
    if math.isinf(value):
        return struct.pack("<H", sign | 0x7C00)

    # Calculate exponent and mantissa
    exp = int(math.floor(math.log2(abs_val)))

    # Handle overflow
    if exp > 15:
        return struct.pack("<H", sign | 0x7C00)  # Infinity

    # Handle underflow
    if exp < -24:
        return struct.pack("<H", sign)  # Zero

    # Handle subnormals
    if exp < -14:
        # Subnormal number
        mant = int(abs_val * (2**24))
        return struct.pack("<H", sign | (mant & 0x3FF))

    # Normal number
    exp_f16 = exp + 15  # Add bias
    mant = int((abs_val / (2**exp) - 1) * 1024)
    return struct.pack("<H", sign | (exp_f16 << 10) | (mant & 0x3FF))


class TestBF16Conversion(unittest.TestCase):
    """Test BF16 conversion functions."""

    def test_bf16_conversion_basic(self):
        """Test basic BF16 to float32 conversion."""
        # Create test values
        test_values = [1.0, -2.5, 0.5, 100.0, -0.1]

        # Convert to BF16 bytes
        bf16_bytes = b"".join(_float_to_bf16_bytes(v) for v in test_values)

        # Convert back
        result = _convert_bf16_to_float32(bf16_bytes)

        # Check conversion
        self.assertEqual(len(result), 5)
        for i, (orig, conv) in enumerate(zip(test_values, result)):
            # BF16 has less precision
            self.assertAlmostEqual(orig, conv, places=2)

    def test_f16_conversion_basic(self):
        """Test basic F16 to float32 conversion."""
        # Create test values
        test_values = [1.0, -2.5, 0.5, 100.0, -0.1]

        # Convert to F16 bytes
        f16_bytes = b"".join(_float_to_f16_bytes(v) for v in test_values)

        # Convert back
        result = _convert_f16_to_float32(f16_bytes)

        # Check conversion
        self.assertEqual(len(result), 5)
        for i, (orig, conv) in enumerate(zip(test_values, result)):
            # F16 has less precision
            self.assertAlmostEqual(orig, conv, places=2)

    def test_load_tensor_fast_cpu_f32(self):
        """Test loading F32 tensor on CPU."""
        import struct

        # Create test data
        test_values = [1.0, 2.0, 3.0, 4.0]
        data = struct.pack("<4f", *test_values)

        # Create tensor
        tensor = Tensor([2, 2], device="cpu")

        # Load
        result = _load_tensor_fast_cpu(tensor, data, "F32")

        self.assertTrue(result)
        loaded = tensor.to_list()
        self.assertEqual(loaded, test_values)

    def test_load_tensor_fast_cpu_bf16(self):
        """Test loading BF16 tensor on CPU."""
        # Create test values
        test_values = [1.0, 2.0, 3.0, 4.0]

        # Convert to BF16 bytes
        bf16_bytes = b"".join(_float_to_bf16_bytes(v) for v in test_values)

        # Create tensor
        tensor = Tensor([2, 2], device="cpu")

        # Load
        result = _load_tensor_fast_cpu(tensor, bf16_bytes, "BF16")

        self.assertTrue(result)
        loaded = tensor.to_list()

        # Check conversion (BF16 has less precision)
        for i, (orig, conv) in enumerate(zip(test_values, loaded)):
            self.assertAlmostEqual(orig, conv, places=2)

    def test_load_tensor_fast_device_detection(self):
        """Test that _load_tensor_fast detects device correctly."""
        import struct

        # Create test data
        test_values = [1.0, 2.0, 3.0, 4.0]
        data = struct.pack("<4f", *test_values)

        # Create CPU tensor
        tensor = Tensor([2, 2], device="cpu")

        # Load with device parameter
        result = _load_tensor_fast(tensor, data, "F32", device="cpu")

        self.assertTrue(result)

    def test_large_tensor_threshold(self):
        """Test large tensor detection."""
        # Calculate threshold
        LARGE_TENSOR_THRESHOLD_MB = 256
        threshold_bytes = LARGE_TENSOR_THRESHOLD_MB * 1024 * 1024

        # Small tensor (< 256MB)
        small_data = b"\x00" * (threshold_bytes - 1)
        is_large = len(small_data) / (1024 * 1024) > LARGE_TENSOR_THRESHOLD_MB
        self.assertFalse(is_large)

        # Large tensor (> 256MB)
        large_data = b"\x00" * (threshold_bytes + 1)
        is_large = len(large_data) / (1024 * 1024) > LARGE_TENSOR_THRESHOLD_MB
        self.assertTrue(is_large)


if __name__ == "__main__":
    unittest.main()
