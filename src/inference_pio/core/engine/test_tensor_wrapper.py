"""
Unit Tests for Tensor Wrapper

Tests for inference_pio.core.engine.tensor_wrapper module.

Usage:
    python -m pytest src/inference_pio/core/engine/test_tensor_wrapper.py -v

    Or run directly:
    python src/inference_pio/core/engine/test_tensor_wrapper.py
"""

import os
import sys
import unittest

# Add src to path
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
)

from inference_pio.core.engine.tensor_wrapper import (  # noqa: E402
    Tensor,
    from_list,
    full,
    ones,
    to_list,
    zeros,
)


class TestTensorCreation(unittest.TestCase):
    """Test tensor creation operations."""

    def test_create_from_data(self):
        """Test creating tensor from data list."""
        data = [1.0, 2.0, 3.0, 4.0]
        shape = [2, 2]

        tensor = Tensor(data=data, shape=shape)

        self.assertIsNotNone(tensor.handle)
        self.assertEqual(tensor.shape, shape)
        self.assertEqual(tensor.get_size(), 4)
        self.assertEqual(tensor.ndim, 2)

        tensor.destroy()

    def test_create_empty_tensor(self):
        """Test creating empty tensor with shape."""
        shape = [3, 4]

        tensor = Tensor(shape=shape)

        self.assertIsNotNone(tensor.handle)
        self.assertEqual(tensor.shape, shape)
        self.assertEqual(tensor.get_size(), 12)
        self.assertEqual(tensor.ndim, 2)

        tensor.destroy()

    def test_create_1d_tensor(self):
        """Test creating 1D tensor."""
        data = [1.0, 2.0, 3.0, 4.0, 5.0]
        shape = [5]

        tensor = Tensor(data=data, shape=shape)

        self.assertEqual(tensor.shape, (5))
        self.assertEqual(tensor.ndim, 1)
        self.assertEqual(tensor.get_size(), 5)

        tensor.destroy()

    def test_create_3d_tensor(self):
        """Test creating 3D tensor."""
        shape = [2, 3, 4]

        tensor = Tensor(shape=shape)

        self.assertEqual(tensor.shape, (2, 3, 4))
        self.assertEqual(tensor.ndim, 3)
        self.assertEqual(tensor.get_size(), 24)

        tensor.destroy()

    def test_create_without_shape_raises(self):
        """Test that creating with data but no shape raises error."""
        with self.assertRaises(ValueError):
            Tensor(data=[1.0, 2.0, 3.0])

    def test_tensor_repr(self):
        """Test string representation."""
        tensor = Tensor(shape=[2, 3])

        repr_str = repr(tensor)

        self.assertIn("Tensor", repr_str)
        self.assertIn("shape", repr_str)

        tensor.destroy()


class TestTensorOperations(unittest.TestCase):
    """Test tensor operations."""

    def test_fill(self):
        """Test filling tensor with value."""
        shape = [2, 3]
        tensor = Tensor(shape=shape)

        tensor.fill(5.0)
        data = tensor.get_data()

        self.assertEqual(len(data), 6)
        self.assertTrue(all(v == 5.0 for v in data))

        tensor.destroy()

    def test_fill_zero(self):
        """Test filling tensor with zero."""
        tensor = zeros([3, 3])
        data = tensor.get_data()

        self.assertEqual(len(data), 9)
        self.assertTrue(all(v == 0.0 for v in data))

        tensor.destroy()

    def test_get_data(self):
        """Test getting data from tensor."""
        original_data = [1.5, 2.5, 3.5, 4.5]
        shape = [2, 2]

        tensor = Tensor(data=original_data, shape=shape)
        retrieved_data = tensor.get_data()

        self.assertEqual(len(retrieved_data), len(original_data))
        for orig, retrieved in zip(original_data, retrieved_data):
            self.assertAlmostEqual(orig, retrieved, places=5)

        tensor.destroy()

    def test_get_shape(self):
        """Test getting tensor shape."""
        shape = [4, 5]
        tensor = Tensor(shape=shape)

        retrieved_shape = tensor.get_shape()

        self.assertEqual(retrieved_shape, shape)

        tensor.destroy()


class TestTensorHelpers(unittest.TestCase):
    """Test helper functions."""

    def test_zeros(self):
        """Test zeros helper function."""
        shape = [2, 3]
        tensor = zeros(shape)

        data = tensor.get_data()
        self.assertEqual(len(data), 6)
        self.assertTrue(all(v == 0.0 for v in data))

        tensor.destroy()

    def test_ones(self):
        """Test ones helper function."""
        shape = [3, 2]
        tensor = ones(shape)

        data = tensor.get_data()
        self.assertEqual(len(data), 6)
        self.assertTrue(all(v == 1.0 for v in data))

        tensor.destroy()

    def test_full(self):
        """Test full helper function."""
        shape = [2, 2]
        value = 7.5
        tensor = full(shape, value)

        data = tensor.get_data()
        self.assertEqual(len(data), 4)
        self.assertTrue(all(v == value for v in data))

        tensor.destroy()

    def test_from_list(self):
        """Test from_list helper function."""
        data = [1.0, 2.0, 3.0, 4.0]
        shape = [2, 2]

        tensor = from_list(data, shape)

        retrieved = tensor.get_data()
        self.assertEqual(len(retrieved), len(data))

        tensor.destroy()

    def test_to_list(self):
        """Test to_list helper function."""
        data = [1.0, 2.0, 3.0, 4.0]
        shape = [2, 2]

        tensor = from_list(data, shape)
        result = to_list(tensor)

        self.assertEqual(len(result), len(data))
        for orig, res in zip(data, result):
            self.assertAlmostEqual(orig, res, places=5)

        tensor.destroy()


class TestTensorMemoryManagement(unittest.TestCase):
    """Test memory management."""

    def test_destroy(self):
        """Test manual destroy."""
        tensor = Tensor(shape=[2, 2])

        self.assertIsNotNone(tensor.handle)

        tensor.destroy()

        self.assertIsNone(tensor.handle)

    def test_double_destroy_safe(self):
        """Test that double destroy is safe."""
        tensor = Tensor(shape=[2, 2])

        tensor.destroy()
        tensor.destroy()  # Should not raise

        self.assertIsNone(tensor.handle)

    def test_context_manager_pattern(self):
        """Test using tensor with manual cleanup pattern."""
        data = [1.0, 2.0, 3.0]
        shape = [3]

        tensor = Tensor(data=data, shape=shape)
        try:
            result = tensor.get_data()
            self.assertEqual(len(result), 3)
        finally:
            tensor.destroy()

        self.assertIsNone(tensor.handle)


class TestTensorProperties(unittest.TestCase):
    """Test tensor properties."""

    def test_device_id(self):
        """Test device ID is CPU (-1)."""
        tensor = Tensor(shape=[2, 2])

        self.assertEqual(tensor.device_id, -1)

        tensor.destroy()

    def test_size_property(self):
        """Test size calculation."""
        shape = [3, 4, 5]
        tensor = Tensor(shape=shape)

        self.assertEqual(tensor.get_size(), 60)

        tensor.destroy()

    def test_ndim_property(self):
        """Test ndim calculation."""
        shape = [2, 3, 4, 5]
        tensor = Tensor(shape=shape)

        self.assertEqual(tensor.ndim, 4)

        tensor.destroy()


class TestTensorEdgeCases(unittest.TestCase):
    """Test edge cases."""

    def test_scalar_tensor(self):
        """Test 0D (scalar) tensor."""
        data = [42.0]
        shape = [1]

        tensor = Tensor(data=data, shape=shape)

        self.assertEqual(tensor.get_size(), 1)
        retrieved = tensor.get_data()
        self.assertAlmostEqual(retrieved[0], 42.0, places=5)

        tensor.destroy()

    def test_large_tensor(self):
        """Test creating large tensor."""
        size = 10000
        shape = [100, 100]

        tensor = zeros(shape)

        self.assertEqual(tensor.get_size(), size)

        tensor.destroy()

    def test_negative_values(self):
        """Test tensor with negative values."""
        data = [-1.0, -2.0, -3.0, 4.0]
        shape = [2, 2]

        tensor = Tensor(data=data, shape=shape)
        retrieved = tensor.get_data()

        self.assertEqual(retrieved, data)

        tensor.destroy()

    def test_float_precision(self):
        """Test float precision preservation."""
        data = [1.23456789, 9.87654321, 0.00000001]
        shape = [3]

        tensor = Tensor(data=data, shape=shape)
        retrieved = tensor.get_data()

        for orig, ret in zip(data, retrieved):
            self.assertAlmostEqual(orig, ret, places=5)

        tensor.destroy()


class TestTensorInvalidOperations(unittest.TestCase):
    """Test invalid operations."""

    def test_get_data_after_destroy(self):
        """Test that getting data after destroy fails gracefully."""
        tensor = Tensor(shape=[2, 2])
        tensor.destroy()

        with self.assertRaises(RuntimeError):
            tensor.get_data()

    def test_fill_after_destroy(self):
        """Test that filling after destroy fails gracefully."""
        tensor = Tensor(shape=[2, 2])
        tensor.destroy()

        with self.assertRaises(RuntimeError):
            tensor.fill(1.0)


def run_tests():
    """Run all tests."""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestTensorCreation))
    suite.addTests(loader.loadTestsFromTestCase(TestTensorOperations))
    suite.addTests(loader.loadTestsFromTestCase(TestTensorHelpers))
    suite.addTests(loader.loadTestsFromTestCase(TestTensorMemoryManagement))
    suite.addTests(loader.loadTestsFromTestCase(TestTensorProperties))
    suite.addTests(loader.loadTestsFromTestCase(TestTensorEdgeCases))
    suite.addTests(loader.loadTestsFromTestCase(TestTensorInvalidOperations))

    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Print summary
    print("\n" + "=" * 70)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Success: {result.wasSuccessful()}")
    print("=" * 70)

    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
