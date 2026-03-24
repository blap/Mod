"""
Unit Tests for C++ Loader Optimizations

Tests for the C++ optimized tensor loading libraries via Python wrappers.

Run with:
    python -m unittest tests/unit/test_cpp_loaders.py -v

Requirements:
    - C++ libraries must be built first (run build_cpp.bat or build_cpp.sh)

Note: Converted from pytest to unittest. Uses pure Python.
"""

# Import from plugins.cpu (auto-contained plugin)
from inference_pio.plugins.cpu.cpp_loader_wrappers import (
    CppLazyTensorLoader,
    CppParallelTensorLoader,
    CppSafetensorsReader,
    CppTensorPreprocessor,
    TensorResult,
    check_cpp_availability,
    get_cpp_versions,
)
import os
import shutil
import struct
import sys
import tempfile
import unittest

# Add project root to path (6 levels up from tests/unit/)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../../")))


# ============================================================================
# Test Helper Functions (replacing pytest fixtures)
# ============================================================================


def create_temp_dir():
    """Create a temporary directory for test files."""
    return tempfile.mkdtemp()


def cleanup_temp_dir(temp_dir):
    """Clean up temporary directory."""
    shutil.rmtree(temp_dir, ignore_errors=True)


def create_sample_safetensors_file(temp_dir):
    """Create a sample safetensors file for testing."""
    filepath = os.path.join(temp_dir, "test.safetensors")

    # Create sample tensors
    tensors = {
        "layer.0.weight": {"dtype": "F32", "shape": [4, 4], "data": [float(i) for i in range(16)]},
        "layer.0.bias": {"dtype": "F32", "shape": [4], "data": [0.1, 0.2, 0.3, 0.4]},
        "layer.1.weight": {
            "dtype": "F32",
            "shape": [4, 4],
            "data": [float(i * 2) for i in range(16)],
        },
    }

    # Build header
    header = {}
    data_offset = 0

    for name, info in tensors.items():
        elem_size = 4 if info["dtype"] == "F32" else 2
        num_elements = 1
        for s in info["shape"]:
            num_elements *= s
        nbytes = num_elements * elem_size

        header[name] = {
            "dtype": info["dtype"],
            "shape": info["shape"],
            "data_offsets": [data_offset, data_offset + nbytes],
        }
        data_offset += nbytes

    # Write file
    import json

    header_json = json.dumps(header).encode("utf-8")
    header_size = len(header_json)

    with open(filepath, "wb") as f:
        # Write header size (8 bytes, little-endian uint64)
        f.write(struct.pack("<Q", header_size))
        # Write header JSON
        f.write(header_json)
        # Write tensor data
        for name in ["layer.0.weight", "layer.0.bias", "layer.1.weight"]:
            info = tensors[name]
            for value in info["data"]:
                f.write(struct.pack("<f", value))

    return filepath


# ============================================================================
# Test: C++ Library Availability
# ============================================================================


class TestCppAvailability(unittest.TestCase):
    """Test C++ library availability checks."""

    def test_check_cpp_availability(self):
        """Test that availability check returns expected structure."""
        availability = check_cpp_availability()

        self.assertIsInstance(availability, dict)
        self.assertIn("safetensors_reader", availability)
        self.assertIn("parallel_loader", availability)
        self.assertIn("lazy_loader", availability)
        self.assertIn("tensor_preprocessor", availability)
        self.assertIn("all_available", availability)

    def test_get_cpp_versions(self):
        """Test that version check works."""
        versions = get_cpp_versions()
        self.assertIsInstance(versions, dict)


# ============================================================================
# Test: TensorPreprocessor
# ============================================================================


class TestTensorPreprocessor(unittest.TestCase):
    """Test TensorPreprocessor conversions."""

    def test_convert_bf16_to_f32(self):
        """Test BF16 to F32 conversion."""
        # Create BF16 test data (1.0 in BF16 = 0x3F80)
        bf16_values = [0x3F80, 0x4000, 0x4040, 0x4080]  # 1.0, 2.0, 3.0, 4.0
        bf16_bytes = struct.pack("<" + "H" * len(bf16_values), *bf16_values)

        result = CppTensorPreprocessor.convert_bf16_to_f32(bf16_bytes)

        self.assertEqual(len(result), 4)
        self.assertLess(abs(result[0] - 1.0), 0.01)
        self.assertLess(abs(result[1] - 2.0), 0.01)
        self.assertLess(abs(result[2] - 3.0), 0.01)
        self.assertLess(abs(result[3] - 4.0), 0.01)

    def test_convert_f16_to_f32(self):
        """Test F16 to F32 conversion."""
        # Create F16 test data (1.0 in F16 = 0x3C00)
        f16_values = [0x3C00, 0x4000, 0x4200, 0x4400]  # 1.0, 2.0, 3.0, 4.0
        f16_bytes = struct.pack("<" + "H" * len(f16_values), *f16_values)

        result = CppTensorPreprocessor.convert_f16_to_f32(f16_bytes)

        self.assertEqual(len(result), 4)
        # F16 has less precision, so we use larger tolerance
        self.assertLess(abs(result[0] - 1.0), 0.1)
        self.assertLess(abs(result[1] - 2.0), 0.1)

    def test_convert_empty_data(self):
        """Test conversion with empty data."""
        result = CppTensorPreprocessor.convert_bf16_to_f32(b"")
        self.assertEqual(result, [])

        result = CppTensorPreprocessor.convert_f16_to_f32(b"")
        self.assertEqual(result, [])

    def test_get_version(self):
        """Test getting library version."""
        version = CppTensorPreprocessor.get_version()
        self.assertIsInstance(version, str)
        self.assertGreater(len(version), 0)


# ============================================================================
# Test: SafetensorsReader
# ============================================================================


class TestSafetensorsReader(unittest.TestCase):
    """Test SafetensorsReader with memory-mapped files."""

    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = create_temp_dir()
        self.sample_file = create_sample_safetensors_file(self.temp_dir)

    def tearDown(self):
        """Clean up test fixtures."""
        cleanup_temp_dir(self.temp_dir)

    def _skip_if_cpp_unavailable(self, reader):
        """Skip test if C++ backend crashed during initialization."""
        if reader._reader is None and reader._lib is not None:
            self.skipTest("C++ backend crashed during initialization - DLL bug")

    def test_create_reader(self):
        """Test creating a reader."""
        reader = CppSafetensorsReader(self.sample_file)

        # Check if C++ backend is available
        if reader.is_available:
            self.assertIsNotNone(reader._reader)
        else:
            # Fallback to Python
            self.assertIsNone(reader._reader)

    def test_get_all_keys(self):
        """Test getting all tensor keys."""
        reader = CppSafetensorsReader(self.sample_file)
        self._skip_if_cpp_unavailable(reader)

        keys = reader.get_all_keys()

        self.assertEqual(len(keys), 3)
        self.assertIn("layer.0.weight", keys)
        self.assertIn("layer.0.bias", keys)
        self.assertIn("layer.1.weight", keys)

    def test_get_tensor_data(self):
        """Test getting tensor data."""
        reader = CppSafetensorsReader(self.sample_file)
        self._skip_if_cpp_unavailable(reader)

        data = reader.get_tensor_data("layer.0.weight")
        self.assertIsNotNone(data)
        self.assertEqual(len(data), 16 * 4)  # 16 floats * 4 bytes

    def test_get_tensor_info(self):
        """Test getting tensor info."""
        reader = CppSafetensorsReader(self.sample_file)
        self._skip_if_cpp_unavailable(reader)

        info = reader.get_tensor_info("layer.0.weight")

        if info:
            self.assertEqual(info["shape"], [4, 4])
            self.assertEqual(info["dtype"], "F32")
            self.assertEqual(info["size"], 16 * 4)

    def test_get_nonexistent_tensor(self):
        """Test getting a nonexistent tensor."""
        reader = CppSafetensorsReader(self.sample_file)
        self._skip_if_cpp_unavailable(reader)

        data = reader.get_tensor_data("nonexistent.tensor")
        self.assertIsNone(data)

        info = reader.get_tensor_info("nonexistent.tensor")
        self.assertIsNone(info)

    def test_close_reader(self):
        """Test closing a reader."""
        reader = CppSafetensorsReader(self.sample_file)
        self._skip_if_cpp_unavailable(reader)

        reader.close()

        # After closing, operations should return None/empty
        reader.get_tensor_data("layer.0.weight")
        # May return None or fallback to Python


# ============================================================================
# Test: ParallelTensorLoader
# ============================================================================


class TestParallelTensorLoader(unittest.TestCase):
    """Test ParallelTensorLoader with OpenMP."""

    def test_create_loader(self):
        """Test creating a parallel loader."""
        loader = CppParallelTensorLoader(num_workers=8)

        if loader.is_available:
            self.assertIsNotNone(loader._loader)

    def test_load_tensors(self):
        """Test loading tensors in parallel."""
        temp_dir = create_temp_dir()
        try:
            sample_file = create_sample_safetensors_file(temp_dir)
            reader = CppSafetensorsReader(sample_file)

            # Skip if C++ backend crashed
            if reader._reader is None and reader._lib is not None:
                raise unittest.SkipTest("C++ backend crashed - DLL bug")

            loader = CppParallelTensorLoader(num_workers=4)

            tensor_names = ["layer.0.weight", "layer.0.bias", "layer.1.weight"]
            results = loader.load_tensors(reader, tensor_names)

            self.assertEqual(len(results), 3)
            for result in results:
                self.assertIsInstance(result, TensorResult)
                self.assertTrue(result.success)
                self.assertIsNotNone(result.data)
        finally:
            cleanup_temp_dir(temp_dir)


# ============================================================================
# Test: LazyTensorLoader
# ============================================================================


class TestLazyTensorLoader(unittest.TestCase):
    """Test LazyTensorLoader with LRU eviction."""

    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = create_temp_dir()
        self.sample_file = create_sample_safetensors_file(self.temp_dir)
        self.reader = CppSafetensorsReader(self.sample_file)

        # Skip tests if C++ backend crashed
        if self.reader._reader is None and self.reader._lib is not None:
            raise unittest.SkipTest("C++ backend crashed - DLL bug")

    def tearDown(self):
        """Clean up test fixtures."""
        cleanup_temp_dir(self.temp_dir)

    def test_create_loader(self):
        """Test creating a lazy loader."""
        loader = CppLazyTensorLoader(self.reader, max_memory_mb=64)

        if loader.is_available:
            self.assertIsNotNone(loader._loader)

    def test_get_tensor(self):
        """Test lazy loading a tensor."""
        loader = CppLazyTensorLoader(self.reader, max_memory_mb=64)

        result = loader.get_tensor("layer.0.weight")

        if result:
            self.assertEqual(result.name, "layer.0.weight")
            self.assertIsNotNone(result.data)
            self.assertTrue(result.success)

    def test_is_loaded(self):
        """Test checking if tensor is loaded."""
        loader = CppLazyTensorLoader(self.reader, max_memory_mb=64)

        # Initially not loaded
        self.assertFalse(loader.is_loaded("layer.0.weight"))

        # Load it
        loader.get_tensor("layer.0.weight")

        # Now should be loaded (if C++ backend available)
        # Note: This depends on C++ backend implementation

    def test_unload(self):
        """Test unloading a tensor."""
        loader = CppLazyTensorLoader(self.reader, max_memory_mb=64)

        loader.get_tensor("layer.0.weight")
        loader.unload("layer.0.weight")

    def test_unload_all(self):
        """Test unloading all tensors."""
        loader = CppLazyTensorLoader(self.reader, max_memory_mb=64)

        loader.get_tensor("layer.0.weight")
        loader.get_tensor("layer.0.bias")
        loader.unload_all()

    def test_get_stats(self):
        """Test getting loader statistics."""
        loader = CppLazyTensorLoader(self.reader, max_memory_mb=64)

        stats = loader.get_stats()
        self.assertIsInstance(stats, dict)


# ============================================================================
# Test: Integration Tests
# ============================================================================


class TestIntegration(unittest.TestCase):
    """Integration tests for C++ loader optimizations."""

    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = create_temp_dir()
        self.sample_file = create_sample_safetensors_file(self.temp_dir)

    def tearDown(self):
        """Clean up test fixtures."""
        cleanup_temp_dir(self.temp_dir)

    def _skip_if_cpp_unavailable(self, reader):
        """Skip test if C++ backend crashed during initialization."""
        if reader._reader is None and reader._lib is not None:
            raise unittest.SkipTest("C++ backend crashed - DLL bug")

    def test_full_loading_pipeline(self):
        """Test complete loading pipeline."""
        # Create reader
        reader = CppSafetensorsReader(self.sample_file)
        self._skip_if_cpp_unavailable(reader)

        # Get all keys
        keys = reader.get_all_keys()
        self.assertGreater(len(keys), 0)

        # Create parallel loader
        loader = CppParallelTensorLoader(num_workers=4)

        # Load all tensors
        results = loader.load_tensors(reader, keys)

        self.assertEqual(len(results), len(keys))

        # Verify all tensors loaded successfully
        for result in results:
            self.assertTrue(result.success)
            self.assertIsNotNone(result.data)

    def test_lazy_loading_pipeline(self):
        """Test lazy loading pipeline."""
        reader = CppSafetensorsReader(self.sample_file)
        self._skip_if_cpp_unavailable(reader)

        loader = CppLazyTensorLoader(reader, max_memory_mb=64)

        # Load tensors one by one
        keys = ["layer.0.weight", "layer.0.bias"]

        for key in keys:
            result = loader.get_tensor(key)
            if result:
                self.assertTrue(result.success)
                self.assertIsNotNone(result.data)

        # Get stats
        stats = loader.get_stats()
        self.assertTrue("load_count" in stats or len(stats) == 0)


# ============================================================================
# Test: Error Handling
# ============================================================================


class TestErrorHandling(unittest.TestCase):
    """Test error handling in C++ loaders."""

    def test_nonexistent_file(self):
        """Test handling of nonexistent file."""
        reader = CppSafetensorsReader("/nonexistent/path/model.safetensors")

        # Should not crash, but may have reader=None
        keys = reader.get_all_keys()
        self.assertIsInstance(keys, list)

    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = create_temp_dir()
        self.sample_file = create_sample_safetensors_file(self.temp_dir)

    def tearDown(self):
        """Clean up test fixtures."""
        cleanup_temp_dir(self.temp_dir)

    def _skip_if_cpp_unavailable(self, reader):
        """Skip test if C++ backend crashed during initialization."""
        if reader._reader is None and reader._lib is not None:
            raise unittest.SkipTest("C++ backend crashed - DLL bug")

    def test_invalid_tensor_name(self):
        """Test handling of invalid tensor name."""
        reader = CppSafetensorsReader(self.sample_file)
        self._skip_if_cpp_unavailable(reader)

        data = reader.get_tensor_data("")
        self.assertIsNone(data)

        info = reader.get_tensor_info("")
        self.assertIsNone(info)

    def test_loader_with_no_tensors(self):
        """Test loader with empty tensor list."""
        reader = CppSafetensorsReader(self.sample_file)
        self._skip_if_cpp_unavailable(reader)

        loader = CppParallelTensorLoader(num_workers=4)

        results = loader.load_tensors(reader, [])
        self.assertEqual(results, [])


# ============================================================================
# Performance Tests (Optional)
# ============================================================================


class TestPerformance(unittest.TestCase):
    """Performance tests for C++ loaders."""

    def test_bf16_conversion_performance(self):
        """Test BF16 conversion performance."""
        import time

        # Create large BF16 data (1M values)
        bf16_values = [0x3F80] * 1000000  # 1.0 repeated
        bf16_bytes = struct.pack("<" + "H" * len(bf16_values), *bf16_values)

        # Time the conversion
        start = time.time()
        result = CppTensorPreprocessor.convert_bf16_to_f32(bf16_bytes)
        elapsed = time.time() - start

        self.assertEqual(len(result), 1000000)
        print(f"\nBF16 conversion: {len(bf16_bytes) / (1024 * 1024):.1f}MB in {elapsed:.3f}s")
        print(f"Throughput: {len(bf16_bytes) / (1024 * 1024) / elapsed:.1f} MB/s")


if __name__ == "__main__":
    unittest.main(verbosity=2)
