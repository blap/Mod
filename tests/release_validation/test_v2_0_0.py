#!/usr/bin/env python3
"""
Testes de validação para release v2.0.0.
"""

import unittest
import warnings
from pathlib import Path

MODEL_PATH = r"H:\Qwen3-VL-2B-Instruct\model.safetensors"

class TestInferencerV2(unittest.TestCase):
    """Testar Inferencer (nova API)."""
    
    def test_inferencer_load(self):
        """Inferencer carrega sem erro."""
        from inference_pio.models.qwen3_vl_2b import Inferencer
        
        inferencer = Inferencer(model_path=MODEL_PATH)
        self.assertIsNotNone(inferencer)
    
    def test_inferencer_generate(self):
        """Inferencer gera texto."""
        from inference_pio.models.qwen3_vl_2b import Inferencer
        
        inferencer = Inferencer(model_path=MODEL_PATH, max_new_tokens=10)
        output = inferencer.generate("test", max_new_tokens=10)
        
        self.assertIsInstance(output, str)
        self.assertTrue(len(output) > 0)
    
    def test_inferencer_encode_decode(self):
        """Inferencer encode/decode funciona."""
        from inference_pio.models.qwen3_vl_2b import Inferencer
        
        inferencer = Inferencer(model_path=MODEL_PATH)
        tokens = inferencer.encode("hello")
        text = inferencer.decode(tokens)
        
        self.assertIsInstance(tokens, list)
        self.assertTrue(len(tokens) > 0)
        self.assertIsInstance(text, str)

class TestWrappersV2(unittest.TestCase):
    """Testar wrappers de compatibilidade."""
    
    def test_qwen3vl_generator_deprecated_warning(self):
        """Qwen3VLGenerator emite warning de deprecated."""
        from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            generator = Qwen3VLGenerator(model_path=MODEL_PATH)
            
            self.assertEqual(len(w), 1)
            self.assertTrue(issubclass(w[0].category, DeprecationWarning))
            self.assertIn("deprecated", str(w[0].message).lower())
    
    def test_qwen3vl_generator_wrapper_works(self):
        """Qwen3VLGenerator wrapper funciona."""
        from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            generator = Qwen3VLGenerator(model_path=MODEL_PATH, max_new_tokens=10)
            output = generator.generate("test", max_new_tokens=10)
            
            self.assertIsInstance(output, str)
            self.assertTrue(len(output) > 0)

class TestDLLsV2(unittest.TestCase):
    """Testar DLLs compiladas."""
    
    def test_dlls_exist(self):
        """DLLs obrigatórias existem."""
        from pathlib import Path
        
        dll_dir = Path(__file__).parent.parent.parent / "src" / "inference_pio" / "plugins" / "common"
        
        required_dlls = [
            "lazy_model_loader.dll",
            "tensor_ops.dll",
            "tensor_common.dll",
            "sampling_ops.dll",
            "tokenizer.dll",
            "libswiglu_tensor_direct.dll",
            "attention_tensor_direct.dll",
            "libkv_cache_manager.dll",
            "libtoken_cache.dll",
            "libspeculative_decode.dll",
            "memory_guardian.dll",
        ]
        
        for dll in required_dlls:
            dll_path = dll_dir / dll
            self.assertTrue(dll_path.exists(), f"DLL não encontrada: {dll}")
    
    def test_dlls_load(self):
        """DLLs carregam sem erro."""
        import ctypes
        from pathlib import Path
        
        dll_dir = Path(__file__).parent.parent.parent / "src" / "inference_pio" / "plugins" / "common"
        
        dlls_to_test = [
            "lazy_model_loader.dll",
            "tensor_ops.dll",
            "tokenizer.dll",
        ]
        
        for dll_name in dlls_to_test:
            dll_path = dll_dir / dll_name
            try:
                lib = ctypes.CDLL(str(dll_path))
                self.assertIsNotNone(lib)
            except Exception as e:
                self.fail(f"Falha ao carregar {dll_name}: {e}")

if __name__ == "__main__":
    unittest.main()
