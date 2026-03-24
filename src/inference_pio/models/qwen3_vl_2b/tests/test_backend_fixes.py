"""
Test script to validate backend fixes for:
1. ctypes.ArgumentError in tensor_embed and rms_norm
2. Access Violation in rms_norm
3. Heap Corruption in __del__
4. Tensor API .data attribute usage

Run: python -m unittest tests/unit/test_backend_fixes.py
"""

from inference_pio.models.qwen3_vl_2b.tests.utils.testing import BaseTestCase
from inference_pio.core.engine.backend import Tensor
import logging
import os
import sys
import unittest

# Add project root to path (6 levels up from tests/unit/)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../../")))


# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)


class TestBackendFixes(BaseTestCase):
    """Test backend fixes for tensor operations."""

    def test_tensor_basic_operations(self):
        """Test basic tensor operations."""
        # Test tensor creation
        t = Tensor([5], device="cpu")
        self.assertIsNotNone(t, "Tensor creation failed")

        # Test load
        t.load([1, 2, 3, 4, 5])
        data = t.to_list()
        self.assertEqual(data, [1.0, 2.0, 3.0, 4.0, 5.0], f"Load failed: {data}")

        # Test fill
        t.fill(0.0)
        data = t.to_list()
        self.assertEqual(data, [0.0, 0.0, 0.0, 0.0, 0.0], f"Fill failed: {data}")

        # Test tensor arithmetic
        t1 = Tensor([3], device="cpu")
        t1.load([1.0, 2.0, 3.0])
        t2 = Tensor([3], device="cpu")
        t2.load([4.0, 5.0, 6.0])

        t3 = t1.add(t2)
        result = t3.to_list()
        expected = [5.0, 7.0, 9.0]
        self.assertEqual(result, expected, f"Add failed: {result} != {expected}")

    def test_rms_norm(self):
        """Test RMS normalization - fixes Access Violation issue."""
        # Create tensors
        t = Tensor([10], device="cpu")
        t.load([1.0] * 10)

        weight = Tensor([10], device="cpu")
        weight.load([1.0] * 10)

        # Test rms_norm with valid weight
        out = t.rms_norm(weight)
        result = out.to_list()
        self.assertEqual(len(result), 10, f"RMS norm output size mismatch: {len(result)}")

        # Test rms_norm with None weight (should raise ValueError)
        with self.assertRaises(ValueError):
            t.rms_norm(None)

        # Test rms_norm with invalid handle (should raise ValueError)
        invalid_tensor = Tensor([10], device="cpu")
        invalid_tensor._handle = None
        with self.assertRaises(ValueError):
            t.rms_norm(invalid_tensor)

    def test_tensor_embed(self):
        """Test tensor embed - fixes ctypes.ArgumentError issue."""
        # Create embedding table [vocab_size, embed_dim]
        vocab_size = 100
        embed_dim = 32
        embedding = Tensor([vocab_size, embed_dim], device="cpu")

        # Load some data
        embedding_data = [float(i % 10) for i in range(vocab_size * embed_dim)]
        embedding.load(embedding_data)

        # Create indices
        indices = Tensor([5], device="cpu")
        indices.load([0, 1, 2, 3, 4])

        # Test embed operation
        out = embedding.embed(indices)
        result_shape = out.shape
        expected_shape = (5, embed_dim)  # [num_indices, embed_dim]
        self.assertEqual(
            result_shape,
            expected_shape,
            f"Embed output shape mismatch: {result_shape} != {expected_shape}",
        )

        # Test embed with None indices (should raise ValueError)
        with self.assertRaises(ValueError):
            embedding.embed(None)

    def test_tensor_destructor(self):
        """Test tensor destructor - fixes Heap Corruption issue."""
        # Create and destroy multiple tensors rapidly
        tensors = []
        for i in range(10):
            t = Tensor([100], device="cpu")
            t.load([float(i)] * 100)
            tensors.append(t)

        # Delete all tensors
        del tensors

        # Test manual deletion
        t1 = Tensor([50], device="cpu")
        t1.load([1.0] * 50)
        del t1

        # Test tensor going out of scope
        def create_tensor():
            t = Tensor([25], device="cpu")
            t.load([2.0] * 25)
            return t.to_list()

        result = create_tensor()
        self.assertEqual(result, [2.0] * 25, f"Tensor scope test failed: {result}")

    def test_tensor_data_api(self):
        """Test that .data attribute is not used (replaced by load/to_list)."""
        t = Tensor([5], device="cpu")

        # Test that .data attribute doesn't exist
        self.assertFalse(hasattr(t, "data"), "Tensor should NOT have .data attribute")

        # Test load method
        t.load([1.0, 2.0, 3.0, 4.0, 5.0])

        # Test to_list method
        data = t.to_list()
        self.assertEqual(data, [1.0, 2.0, 3.0, 4.0, 5.0], f"to_list failed: {data}")

    def test_tensor_validation(self):
        """Test tensor handle validation."""
        # Test valid tensor
        t = Tensor([10], device="cpu")
        self.assertIsNotNone(t._handle, "Valid tensor should have non-None handle")

        # Test tensor properties
        self.assertEqual(t.shape, (10,), f"Shape mismatch: {t.shape}")
        self.assertEqual(t.size, 10, f"Size mismatch: {t.size}")
        self.assertEqual(t.ndim, 1, f"Ndim mismatch: {t.ndim}")

        # Test 2D tensor
        t2d = Tensor([3, 4], device="cpu")
        self.assertEqual(t2d.shape, (3, 4), f"2D shape mismatch: {t2d.shape}")
        self.assertEqual(t2d.size, 12, f"2D size mismatch: {t2d.size}")


if __name__ == "__main__":
    unittest.main()
