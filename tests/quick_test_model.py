#!/usr/bin/env python3
"""
Quick Test - Qwen3-VL-2B Model Load

Minimal test for model creation and validation.
"""

import unittest
import os
import sys
import time

sys.path.insert(0, os.path.abspath('.'))

MODEL_PATH = "H:/Qwen3-VL-2B-Instruct"


def get_all_parameters(module):
    """Recursively get all parameters from a module."""
    params = []
    if hasattr(module, '_parameters'):
        for name, param in module._parameters.items():
            if param is not None:
                params.append(param)
    if hasattr(module, '_modules'):
        for name, sub_module in module._modules.items():
            if sub_module is not None:
                params.extend(get_all_parameters(sub_module))
    return params


class TestQuickModelLoad(unittest.TestCase):
    """Quick model load tests for Qwen3-VL-2B."""

    def test_model_path_exists(self):
        """Test 1: Check model path exists."""
        self.assertTrue(os.path.exists(MODEL_PATH), f"Model path {MODEL_PATH} should exist")

    def test_weight_file_exists(self):
        """Test 2: Check weight file exists."""
        weight_file = os.path.join(MODEL_PATH, "model.safetensors")
        if os.path.exists(weight_file):
            size_gb = os.path.getsize(weight_file) / (1024**3)
            self.assertGreater(size_gb, 0, "Weight file should have size")

    def test_model_creation(self):
        """Test 3: Create model."""
        from inference_pio.models.qwen3_vl_2b import Qwen3VL2BModel, Qwen3VL2BConfig

        config = Qwen3VL2BConfig()
        self.assertEqual(config.vocab_size, 151936)
        self.assertEqual(config.hidden_size, 2048)
        self.assertEqual(config.num_hidden_layers, 28)

        model = Qwen3VL2BModel(config, skip_weight_init=True, skip_vision=True)
        self.assertIsNotNone(model)

    def test_parameter_count(self):
        """Test 4: Count parameters."""
        from inference_pio.models.qwen3_vl_2b import Qwen3VL2BModel, Qwen3VL2BConfig

        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config, skip_weight_init=True, skip_vision=True)

        total_params = sum(p.size for p in get_all_parameters(model))
        self.assertGreater(total_params, 0, "Model should have parameters")

    def test_forward_pass(self):
        """Test 5: Quick forward pass test."""
        from inference_pio.models.qwen3_vl_2b import Qwen3VL2BModel, Qwen3VL2BConfig
        from inference_pio.core.engine.backend import Tensor

        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config, skip_weight_init=True, skip_vision=True)

        # Create small input
        input_ids = Tensor([1, 8], device='cpu')
        input_ids.load([float(x) for x in [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007]])

        outputs = model(input_ids)
        
        self.assertIsNotNone(outputs)
        if hasattr(outputs, 'logits'):
            self.assertEqual(len(outputs.logits.shape), 3)


if __name__ == '__main__':
    unittest.main()
