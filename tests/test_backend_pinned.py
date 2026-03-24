"""
Testes unitários para a classe Backend.

Testa a classe Backend sem dependência de CUDA, validando:
- Inicialização com/sem pinned memory
- Alocação de buffers (fallback para CPU)
- Liberação de buffers
- Métodos de transferência (fallback)
"""

import unittest
import sys
import os

# Adicionar src ao path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from inference_pio.core.engine.backend import Backend, HAS_CUDA


class TestBackendClass(unittest.TestCase):
    """Testes para a classe Backend."""

    def test_backend_inicializa_com_pinned(self):
        """Testar inicialização com pinned memory habilitado."""
        backend = Backend(use_pinned_memory=True)
        
        self.assertTrue(backend.use_pinned_memory)
        self.assertIsInstance(backend.pinned_buffers, dict)
        self.assertEqual(len(backend.pinned_buffers), 0)

    def test_backend_inicializa_sem_pinned(self):
        """Testar inicialização com pinned memory desabilitado."""
        backend = Backend(use_pinned_memory=False)
        
        self.assertFalse(backend.use_pinned_memory)
        self.assertIsInstance(backend.pinned_buffers, dict)

    def test_backend_aloca_buffer_pinned(self):
        """Testar alocação de buffer pinned."""
        backend = Backend(use_pinned_memory=True)
        
        ptr = backend.allocate_pinned_buffer("test_buffer", 1024)
        
        # Deve retornar algum buffer (pinned ou fallback)
        self.assertIsNotNone(ptr)
        self.assertIn("test_buffer", backend.pinned_buffers)

    def test_backend_aloca_buffer_nome_repetido(self):
        """Testar realocação de buffer com mesmo nome."""
        backend = Backend(use_pinned_memory=True)
        
        ptr1 = backend.allocate_pinned_buffer("reusable", 512)
        self.assertIsNotNone(ptr1)
        
        # Realocar com mesmo nome
        ptr2 = backend.allocate_pinned_buffer("reusable", 1024)
        self.assertIsNotNone(ptr2)
        
        # Deve ter apenas 1 buffer no dict
        self.assertEqual(len(backend.pinned_buffers), 1)

    def test_backend_libera_buffer_pinned(self):
        """Testar liberação de buffer pinned."""
        backend = Backend(use_pinned_memory=True)
        
        backend.allocate_pinned_buffer("temp", 256)
        self.assertIn("temp", backend.pinned_buffers)
        
        backend.free_pinned_buffer("temp")
        self.assertNotIn("temp", backend.pinned_buffers)

    def test_backend_libera_buffer_inexistente(self):
        """Testar liberação de buffer que não existe."""
        backend = Backend(use_pinned_memory=True)
        
        # Não deve levantar exceção
        backend.free_pinned_buffer("nao_existe")

    def test_backend_libera_todos_buffers(self):
        """Testar liberação de todos os buffers."""
        backend = Backend(use_pinned_memory=True)
        
        backend.allocate_pinned_buffer("buf1", 100)
        backend.allocate_pinned_buffer("buf2", 200)
        backend.allocate_pinned_buffer("buf3", 300)
        
        self.assertEqual(len(backend.pinned_buffers), 3)
        
        backend.free_all_pinned_buffers()
        
        self.assertEqual(len(backend.pinned_buffers), 0)

    def test_backend_aloca_tamanho_zero(self):
        """Testar alocação com tamanho zero."""
        backend = Backend(use_pinned_memory=True)
        
        ptr = backend.allocate_pinned_buffer("zero", 0)
        
        # Tamanho zero deve retornar None
        self.assertIsNone(ptr)

    def test_backend_aloca_tamanho_negativo(self):
        """Testar alocação com tamanho negativo."""
        backend = Backend(use_pinned_memory=True)
        
        ptr = backend.allocate_pinned_buffer("negativo", -100)
        
        # Tamanho negativo deve retornar None
        self.assertIsNone(ptr)

    def test_backend_cria_stream(self):
        """Testar criação de CUDA stream."""
        backend = Backend(use_pinned_memory=True)
        
        stream = backend.create_stream()
        
        # Sem CUDA, stream deve ser None
        if not HAS_CUDA:
            self.assertIsNone(stream)
        else:
            # Com CUDA, deve retornar stream
            self.assertIsNotNone(stream)

    def test_backend_sincroniza_stream_none(self):
        """Testar sincronização com stream None."""
        backend = Backend(use_pinned_memory=True)
        
        # Não deve levantar exceção
        backend.synchronize_stream(None)

    def test_backend_destroy_stream_none(self):
        """Testar destruição de stream None."""
        backend = Backend(use_pinned_memory=True)
        
        # Não deve levantar exceção
        backend.destroy_stream(None)

    def test_backend_memcpy_async_none(self):
        """Testar memcpy async com CUDA não disponível."""
        backend = Backend(use_pinned_memory=True)
        
        # Não deve levantar exceção
        backend.memcpy_async_h2d(None, None, 100, None)
        backend.memcpy_async_d2h(None, None, 100, None)

    def test_backend_h2d_async(self):
        """Testar transferência h2d_async."""
        backend = Backend(use_pinned_memory=True)
        
        # Alocar buffer
        ptr = backend.allocate_pinned_buffer("h2d_src", 100)
        
        # Não deve levantar exceção
        backend.h2d_async(None, ptr, 100, None)

    def test_backend_d2h_async(self):
        """Testar transferência d2h_async."""
        backend = Backend(use_pinned_memory=True)
        
        # Alocar buffer
        ptr = backend.allocate_pinned_buffer("d2h_dst", 100)
        
        # Não deve levantar exceção
        backend.d2h_async(ptr, None, 100, None)

    def test_backend_create_tensor_cpu(self):
        """Testar criação de tensor CPU."""
        backend = Backend(use_pinned_memory=True)
        
        tensor = backend.create_tensor(shape=[10, 20], device="cpu")
        
        self.assertIsNotNone(tensor)
        self.assertEqual(tensor.shape, (10, 20))

    def test_backend_cleanup_no_error(self):
        """Testar que destructor não levanta exceção."""
        backend = Backend(use_pinned_memory=True)
        backend.allocate_pinned_buffer("buf1", 100)
        backend.allocate_pinned_buffer("buf2", 200)
        
        # Destructor deve rodar sem erro
        del backend


class TestBackendFallback(unittest.TestCase):
    """Testes de fallback quando CUDA não disponível."""

    def test_backend_fallback_log(self):
        """Testar que backend loga fallback quando CUDA não disponível."""
        # Este teste valida o comportamento de fallback
        backend = Backend(use_pinned_memory=True)
        
        # Se CUDA não disponível, deve ter fallback
        if not HAS_CUDA:
            # Buffers alocados devem ser fallback (ctypes buffer)
            ptr = backend.allocate_pinned_buffer("fallback_test", 1024)
            self.assertIsNotNone(ptr)


if __name__ == '__main__':
    unittest.main(verbosity=2)
