"""
Testes para Pinned Memory no Backend CUDA

Testes unitários para validação das funcionalidades de pinned memory:
1. Alocação de pinned memory
2. Transferência CPU→GPU com pinned
3. Transferência GPU→CPU com pinned
4. Liberação de pinned memory
5. Fallback se alocação falhar
6. Comparação de performance (pinned vs normal)

Estes testes seguem o padrão TDD - escritos antes da implementação.
"""

import ctypes
import time
import unittest
import sys
import os

# Adicionar src ao path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from inference_pio.core.engine.backend import (
    Backend,
    allocate_pinned,
    free_pinned,
    HAS_CUDA,
    _lib_cuda,
)


class TestPinnedMemoryAllocation(unittest.TestCase):
    """Testes para alocação de pinned memory."""

    def setUp(self):
        """Configurar antes de cada teste."""
        self.buffer_size = 1024 * 1024  # 1MB para testes
        self.allocated_ptr = None

    def tearDown(self):
        """Limpar após cada teste."""
        if self.allocated_ptr is not None:
            try:
                free_pinned(self.allocated_ptr)
            except Exception:
                pass  # Ignorar erros no cleanup

    @unittest.skipIf(not HAS_CUDA, "CUDA não disponível")
    def test_alocar_pinned_memory_basico(self):
        """Testar alocação básica de pinned memory."""
        ptr = allocate_pinned(self.buffer_size)
        self.assertIsNotNone(ptr, "Pinned memory não deve ser None")
        self.allocated_ptr = ptr

    @unittest.skipIf(not HAS_CUDA, "CUDA não disponível")
    def test_alocar_pinned_memory_tamanho_pequeno(self):
        """Testar alocação de pinned memory com tamanho pequeno (1KB)."""
        small_size = 1024  # 1KB
        ptr = allocate_pinned(small_size)
        self.assertIsNotNone(ptr, "Pinned memory pequena não deve ser None")
        self.allocated_ptr = ptr

    @unittest.skipIf(not HAS_CUDA, "CUDA não disponível")
    def test_alocar_pinned_memory_tamanho_grande(self):
        """Testar alocação de pinned memory com tamanho grande (100MB)."""
        large_size = 100 * 1024 * 1024  # 100MB
        ptr = allocate_pinned(large_size)
        self.assertIsNotNone(ptr, "Pinned memory grande não deve ser None")
        self.allocated_ptr = ptr

    @unittest.skipIf(not HAS_CUDA, "CUDA não disponível")
    def test_alocar_pinned_memory_tamanho_zero(self):
        """Testar alocação de pinned memory com tamanho zero."""
        ptr = allocate_pinned(0)
        # Deve retornar None ou falhar graciosamente
        self.assertIsNone(ptr, "Tamanho zero deve retornar None")

    @unittest.skipIf(not HAS_CUDA, "CUDA não disponível")
    def test_liberar_pinned_memory(self):
        """Testar liberação de pinned memory."""
        ptr = allocate_pinned(self.buffer_size)
        self.assertIsNotNone(ptr)
        # Liberar não deve levantar exceção
        free_pinned(ptr)
        self.allocated_ptr = None  # Marcar como já liberado

    @unittest.skipIf(not HAS_CUDA, "CUDA não disponível")
    def test_liberar_pinned_memory_none(self):
        """Testar liberação de pinned memory com None."""
        # Não deve levantar exceção
        free_pinned(None)

    def test_fallback_pinned_memory_falha(self):
        """Testar fallback quando pinned memory falha."""
        # Simular falha alocando memória excessiva
        huge_size = 1024 * 1024 * 1024 * 100  # 100GB (deve falhar)
        ptr = allocate_pinned(huge_size)
        # Deve retornar None graciosamente quando alocação falha
        self.assertIsNone(ptr, "Alocação excessiva deve retornar None")


class TestPinnedMemoryTransfer(unittest.TestCase):
    """Testes para transferências com pinned memory."""

    def setUp(self):
        """Configurar antes de cada teste."""
        if not HAS_CUDA:
            self.skipTest("CUDA não disponível")
        self.buffer_size = 4096  # 4KB de floats
        self.backend = Backend()
        self.pinned_buffer = None

    def tearDown(self):
        """Limpar após cada teste."""
        if self.pinned_buffer is not None:
            try:
                free_pinned(self.pinned_buffer)
            except Exception:
                pass

    def test_transferir_cpu_gpu_com_pinned(self):
        """Testar transferência CPU→GPU usando pinned memory."""
        # Alocar buffer pinned
        self.pinned_buffer = allocate_pinned(self.buffer_size)
        self.assertIsNotNone(self.pinned_buffer)

        # Criar dados na CPU
        data = [float(i) for i in range(self.buffer_size // 4)]
        c_data = (ctypes.c_float * len(data))(*data)

        # Alocar tensor na GPU
        tensor_gpu = self.backend.create_tensor(
            shape=[self.buffer_size // 4],
            device="cuda:0"
        )

        # Copiar dados para buffer pinned
        ctypes.memmove(self.pinned_buffer, c_data, self.buffer_size)

        # Transferir pinned→GPU (usando cudaMemcpyAsync)
        stream = self.backend.create_stream()
        self.backend.memcpy_async_h2d(
            dst=tensor_gpu.data_ptr(),
            src=self.pinned_buffer,
            size=self.buffer_size,
            stream=stream
        )
        self.backend.synchronize_stream(stream)

        # Verificar dados na GPU
        result = tensor_gpu.to_list()
        self.assertEqual(len(result), len(data))
        for i in range(min(10, len(data))):  # Verificar primeiros 10
            self.assertAlmostEqual(result[i], data[i], places=5)

    def test_transferir_gpu_cpu_com_pinned(self):
        """Testar transferência GPU→CPU usando pinned memory."""
        # Alocar buffer pinned
        self.pinned_buffer = allocate_pinned(self.buffer_size)
        self.assertIsNotNone(self.pinned_buffer)

        # Criar dados na GPU
        data = [float(i * 2.5) for i in range(self.buffer_size // 4)]
        tensor_gpu = self.backend.create_tensor(
            shape=[self.buffer_size // 4],
            device="cuda:0",
            data=data
        )

        # Transferir GPU→pinned
        stream = self.backend.create_stream()
        self.backend.memcpy_async_d2h(
            dst=self.pinned_buffer,
            src=tensor_gpu.data_ptr(),
            size=self.buffer_size,
            stream=stream
        )
        self.backend.synchronize_stream(stream)

        # Ler dados do buffer pinned
        c_data = (ctypes.c_float * (self.buffer_size // 4)).from_address(
            ctypes.addressof(self.pinned_buffer.contents)
        )

        # Verificar dados
        for i in range(min(10, len(data))):
            self.assertAlmostEqual(c_data[i], data[i], places=5)

    def test_transferir_sem_pinned_fallback(self):
        """Testar transferência sem pinned memory (fallback síncrono)."""
        # Criar dados na GPU sem pinned buffer
        data = [float(i) for i in range(100)]
        tensor_gpu = self.backend.create_tensor(
            shape=[100],
            device="cuda:0",
            data=data
        )

        # Transferência síncrona normal
        result = tensor_gpu.to_list()
        self.assertEqual(len(result), 100)
        for i in range(10):
            self.assertAlmostEqual(result[i], float(i), places=5)


class TestBackendPinnedMemoryIntegration(unittest.TestCase):
    """Testes de integração do Backend com pinned memory."""

    def setUp(self):
        """Configurar antes de cada teste."""
        if not HAS_CUDA:
            self.skipTest("CUDA não disponível")

    def test_backend_inicializa_pinned_memory(self):
        """Testar que Backend inicializa suporte a pinned memory."""
        backend = Backend()
        # Verificar atributos de pinned memory
        self.assertTrue(hasattr(backend, 'use_pinned_memory'))
        self.assertTrue(hasattr(backend, 'pinned_buffers'))
        self.assertIsInstance(backend.pinned_buffers, dict)

    def test_backend_aloca_buffer_pinned(self):
        """Testar método allocate_pinned_buffer do Backend."""
        backend = Backend()
        ptr = backend.allocate_pinned_buffer("test_buffer", 1024)
        self.assertIsNotNone(ptr, "Buffer pinned não deve ser None")
        self.assertIn("test_buffer", backend.pinned_buffers)

    def test_backend_aloca_buffer_pinned_fallback(self):
        """Testar fallback do allocate_pinned_buffer."""
        backend = Backend()
        # Tamanho excessivo deve forçar fallback
        ptr = backend.allocate_pinned_buffer("huge_buffer", 1024 * 1024 * 1024 * 100)
        # Fallback deve retornar buffer normal (não None)
        self.assertIsNotNone(ptr)

    def test_backend_libera_buffer_pinned(self):
        """Testar liberação de buffer pinned."""
        backend = Backend()
        ptr = backend.allocate_pinned_buffer("temp_buffer", 1024)
        backend.free_pinned_buffer("temp_buffer")
        self.assertNotIn("temp_buffer", backend.pinned_buffers)

    def test_backend_h2d_async_com_pinned(self):
        """Testar transferência h2d_async com pinned memory."""
        backend = Backend()
        backend.use_pinned_memory = True

        # Alocar buffer pinned
        ptr = backend.allocate_pinned_buffer("h2d_src", 4096)

        # Criar tensor GPU
        tensor_gpu = backend.create_tensor(
            shape=[1024],
            device="cuda:0"
        )

        # Transferir async
        stream = backend.create_stream()
        backend.h2d_async(
            dst=tensor_gpu.data_ptr(),
            src=ptr,
            size=4096,
            stream=stream
        )
        backend.synchronize_stream(stream)

    def test_backend_d2h_async_com_pinned(self):
        """Testar transferência d2h_async com pinned memory."""
        backend = Backend()
        backend.use_pinned_memory = True

        # Criar tensor GPU com dados
        data = [float(i) for i in range(100)]
        tensor_gpu = backend.create_tensor(
            shape=[100],
            device="cuda:0",
            data=data
        )

        # Alocar buffer pinned
        ptr = backend.allocate_pinned_buffer("d2h_dst", 400)

        # Transferir async
        stream = backend.create_stream()
        backend.d2h_async(
            dst=ptr,
            src=tensor_gpu.data_ptr(),
            size=400,
            stream=stream
        )
        backend.synchronize_stream(stream)


class TestPinnedMemoryPerformance(unittest.TestCase):
    """Testes de performance comparando pinned vs normal memory."""

    def setUp(self):
        """Configurar antes de cada teste."""
        if not HAS_CUDA:
            self.skipTest("CUDA não disponível")
        self.buffer_size = 10 * 1024 * 1024  # 10MB
        self.backend = Backend()
        self.num_iterations = 10

    def test_performance_pinned_vs_normal_h2d(self):
        """Comparar performance H2D: pinned vs normal memory."""
        # Criar dados de teste
        data = [float(i) for i in range(self.buffer_size // 4)]

        # Teste com memória normal (síncrona)
        start = time.perf_counter()
        for _ in range(self.num_iterations):
            tensor = self.backend.create_tensor(
                shape=[self.buffer_size // 4],
                device="cuda:0",
                data=data
            )
            del tensor
        normal_time = time.perf_counter() - start

        # Teste com pinned memory (async)
        pinned_buffer = allocate_pinned(self.buffer_size)
        c_data = (ctypes.c_float * len(data))(*data)
        ctypes.memmove(pinned_buffer, c_data, self.buffer_size)

        stream = self.backend.create_stream()
        tensor = self.backend.create_tensor(
            shape=[self.buffer_size // 4],
            device="cuda:0"
        )

        start = time.perf_counter()
        for _ in range(self.num_iterations):
            self.backend.memcpy_async_h2d(
                dst=tensor.data_ptr(),
                src=pinned_buffer,
                size=self.buffer_size,
                stream=stream
            )
            self.backend.synchronize_stream(stream)
        pinned_time = time.perf_counter() - start

        free_pinned(pinned_buffer)

        # Pinned deve ser mais rápido (margem de 10%)
        # Nota: Em alguns casos a diferença pode ser pequena
        print(f"\nH2D - Normal: {normal_time:.4f}s, Pinned: {pinned_time:.4f}s")
        # Não assertar rigidamente pois depende do hardware

    def test_performance_pinned_vs_normal_d2h(self):
        """Comparar performance D2H: pinned vs normal memory."""
        # Criar tensor GPU com dados
        data = [float(i) for i in range(1000000)]  # ~4MB
        tensor = self.backend.create_tensor(
            shape=[len(data)],
            device="cuda:0",
            data=data
        )

        # Teste com memória normal (to_list síncrono)
        start = time.perf_counter()
        for _ in range(self.num_iterations):
            _ = tensor.to_list()
        normal_time = time.perf_counter() - start

        # Teste com pinned memory (async)
        pinned_buffer = allocate_pinned(len(data) * 4)
        stream = self.backend.create_stream()

        start = time.perf_counter()
        for _ in range(self.num_iterations):
            self.backend.memcpy_async_d2h(
                dst=pinned_buffer,
                src=tensor.data_ptr(),
                size=len(data) * 4,
                stream=stream
            )
            self.backend.synchronize_stream(stream)
        pinned_time = time.perf_counter() - start

        free_pinned(pinned_buffer)

        print(f"\nD2H - Normal: {normal_time:.4f}s, Pinned: {pinned_time:.4f}s")
        # Não assertar rigidamente pois depende do hardware


class TestPinnedMemoryEdgeCases(unittest.TestCase):
    """Testes para casos extremos e erros."""

    def setUp(self):
        """Configurar antes de cada teste."""
        if not HAS_CUDA:
            self.skipTest("CUDA não disponível")

    def test_alocar_multiplos_buffers(self):
        """Testar alocação de múltiplos buffers pinned."""
        buffers = []
        try:
            for i in range(5):
                ptr = allocate_pinned(1024 * 1024)  # 1MB cada
                self.assertIsNotNone(ptr)
                buffers.append(ptr)
        finally:
            for buf in buffers:
                free_pinned(buf)

    def test_buffer_pinned_reutilizacao(self):
        """Testar reutilização de buffer pinned."""
        ptr = allocate_pinned(4096)
        self.assertIsNotNone(ptr)

        # Escrever dados
        data1 = (ctypes.c_float * 100)(*range(100))
        ctypes.memmove(ptr, data1, 400)

        # Reutilizar com novos dados
        data2 = (ctypes.c_float * 100)(*range(100, 200))
        ctypes.memmove(ptr, data2, 400)

        free_pinned(ptr)

    def test_pinned_memory_concorrencia(self):
        """Testar alocação concorrente de pinned memory."""
        import threading

        results = []
        errors = []

        def allocate_worker(size, result_list, error_list):
            try:
                ptr = allocate_pinned(size)
                result_list.append(ptr)
                if ptr:
                    free_pinned(ptr)
            except Exception as e:
                error_list.append(e)

        threads = []
        for i in range(4):
            t = threading.Thread(
                target=allocate_worker,
                args=(1024 * 1024, results, errors)
            )
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        # Todos devem completar sem erro
        self.assertEqual(len(errors), 0)
        # Pelo menos alguns devem ter sucesso
        self.assertGreater(len([r for r in results if r is not None]), 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
