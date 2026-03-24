#!/usr/bin/env python3
"""
Teste para SwiGLU MLP CUDA implementation.
"""

import unittest
import sys
import os

# Adicionar src ao path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))


class TestSwiGLUMlpCuda(unittest.TestCase):
    """Testes para SwiGLU MLP CUDA."""

    def test_method_exists(self):
        """Verificar se método _swiglu_mlp_gpu existe."""
        from inference_pio.models.qwen3_vl_2b.qwen3vl_gpu_forward import Qwen3VLGPUForward
        
        fwd = Qwen3VLGPUForward.__new__(Qwen3VLGPUForward)
        fwd.cuda_libs = {}
        fwd.HIDDEN_SIZE = 2048
        fwd.INTERMEDIATE_SIZE = 5632
        
        self.assertTrue(hasattr(fwd, '_swiglu_mlp_gpu'))

    def test_method_callable(self):
        """Verificar se método pode ser chamado."""
        import ctypes
        from inference_pio.models.qwen3_vl_2b.qwen3vl_gpu_forward import Qwen3VLGPUForward
        
        fwd = Qwen3VLGPUForward.__new__(Qwen3VLGPUForward)
        fwd.cuda_libs = {}
        fwd.HIDDEN_SIZE = 2048
        fwd.INTERMEDIATE_SIZE = 5632
        
        # Criar hidden state dummy
        hidden_data = (ctypes.c_float * fwd.HIDDEN_SIZE)()
        hidden = ctypes.pointer(hidden_data)
        
        # Chamar método (deve fallback para CPU sem DLL)
        result = fwd._swiglu_mlp_gpu(0, hidden)
        
        # Deve retornar algo (mesmo que seja fallback)
        self.assertIsNotNone(result)

    def test_fallback_without_dll(self):
        """Verificar fallback quando DLL não está carregada."""
        import ctypes
        from inference_pio.models.qwen3_vl_2b.qwen3vl_gpu_forward import Qwen3VLGPUForward
        
        fwd = Qwen3VLGPUForward.__new__(Qwen3VLGPUForward)
        fwd.cuda_libs = {}  # Sem DLLs
        fwd.HIDDEN_SIZE = 2048
        fwd.INTERMEDIATE_SIZE = 5632
        
        hidden_data = (ctypes.c_float * fwd.HIDDEN_SIZE)(1.0)
        hidden = ctypes.pointer(hidden_data)
        
        result = fwd._swiglu_mlp_gpu(0, hidden)
        
        # Sem DLL, deve retornar input original
        self.assertEqual(result, hidden)


if __name__ == '__main__':
    unittest.main()
