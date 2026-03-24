#!/usr/bin/env python3
"""
Teste de Integração - Qwen3VLInferencePipeline

Verifica se a API unificada está funcionando corretamente.
"""

import unittest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))


class TestIntegration(unittest.TestCase):
    """Integration tests for Qwen3VLInferencePipeline."""

    def test_import(self):
        """Test 1: Import Qwen3VLInferencePipeline."""
        from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

        self.assertIsNotNone(Qwen3VLInferencePipeline)

    def test_class_attributes(self):
        """Test 2: Verify class attributes."""
        from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

        self.assertTrue(hasattr(Qwen3VLInferencePipeline, '__init__'), "Missing __init__")
        self.assertTrue(hasattr(Qwen3VLInferencePipeline, 'generate'), "Missing generate")
        self.assertTrue(hasattr(Qwen3VLInferencePipeline, '__call__'), "Missing __call__")

    def test_tokenizer_import(self):
        """Test 3: Verify Tokenizer and Config imports."""
        from inference_pio.models.qwen3_vl_2b import Qwen3VLTokenizer, Qwen3VL2BConfig

        self.assertIsNotNone(Qwen3VLTokenizer)
        self.assertIsNotNone(Qwen3VL2BConfig)

    def test_package_structure(self):
        """Test 4: Verify package structure."""
        import inference_pio.models.qwen3_vl_2b as pkg

        self.assertTrue(hasattr(pkg, 'Qwen3VLInferencePipeline'), "Qwen3VLInferencePipeline not exported")
        self.assertTrue(hasattr(pkg, 'Qwen3VLTokenizer'), "Qwen3VLTokenizer not exported")
        self.assertTrue(hasattr(pkg, 'Qwen3VL2BConfig'), "Qwen3VL2BConfig not exported")
        self.assertIn('Qwen3VLInferencePipeline', pkg.__all__, "Qwen3VLInferencePipeline not in __all__")


if __name__ == "__main__":
    unittest.main()
