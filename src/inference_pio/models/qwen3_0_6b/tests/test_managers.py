"""
Testes para Gerenciadores (KVCacheManager, MemoryManager)

Testes unitários seguindo TDD para os gerenciadores internos.
"""

import unittest
import sys
import os

# Adicionar path para imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))

from inference_pio.core.engine.backend import Tensor
from inference_pio.models.qwen3_0_6b.managers.kv_cache import KVCacheManager
from inference_pio.models.qwen3_0_6b.managers.memory import MemoryManager


class TestKVCacheManager(unittest.TestCase):
    """Testes para KVCacheManager."""

    def test_kv_cache_creation(self):
        """Testa criação do KVCacheManager."""
        manager = KVCacheManager(
            batch_size=2,
            max_seq_len=512,
            num_layers=4,
            num_kv_heads=8,
            head_dim=128,
            device="cpu"
        )

        self.assertEqual(manager.batch_size, 2)
        self.assertEqual(manager.max_seq_len, 512)
        self.assertEqual(manager.num_layers, 4)
        self.assertEqual(manager.num_kv_heads, 8)
        self.assertEqual(manager.head_dim, 128)
        self.assertTrue(manager.is_initialized)

    def test_kv_cache_get_cache(self):
        """Testa obtenção de cache por camada."""
        manager = KVCacheManager(
            batch_size=1,
            max_seq_len=256,
            num_layers=2,
            num_kv_heads=4,
            head_dim=64,
            device="cpu"
        )

        # Obter cache da camada 0
        cache = manager.get_cache(0)

        self.assertIsNotNone(cache)
        k_cache, v_cache = cache

        # Verificar shapes
        expected_shape = (1, 256, 4, 64)
        self.assertEqual(k_cache.shape, expected_shape)
        self.assertEqual(v_cache.shape, expected_shape)

    def test_kv_cache_get_all_caches(self):
        """Testa obtenção de todos os caches."""
        manager = KVCacheManager(
            batch_size=1,
            max_seq_len=128,
            num_layers=3,
            num_kv_heads=2,
            head_dim=32,
            device="cpu"
        )

        all_caches = manager.get_all_caches()

        # Deve ter um cache por camada
        self.assertEqual(len(all_caches), 3)

        # Cada cache deve ser uma tupla (k, v)
        for cache in all_caches:
            self.assertIsInstance(cache, tuple)
            self.assertEqual(len(cache), 2)

    def test_kv_cache_invalid_layer_index(self):
        """Testa índice de camada inválido."""
        manager = KVCacheManager(
            batch_size=1,
            max_seq_len=128,
            num_layers=2,
            num_kv_heads=2,
            head_dim=32,
            device="cpu"
        )

        # Índice negativo
        with self.assertRaises(ValueError):
            manager.get_cache(-1)

        # Índice maior que número de camadas
        with self.assertRaises(ValueError):
            manager.get_cache(10)

    def test_kv_cache_update(self):
        """Testa atualização de cache."""
        manager = KVCacheManager(
            batch_size=1,
            max_seq_len=128,
            num_layers=2,
            num_kv_heads=2,
            head_dim=32,
            device="cpu"
        )

        # Criar novos K e V
        k = Tensor([1, 10, 2, 32], device="cpu")
        k.fill(1.0)
        v = Tensor([1, 10, 2, 32], device="cpu")
        v.fill(2.0)

        # Atualizar cache na posição 0
        manager.update_cache(layer_idx=0, k=k, v=v, cache_position=0)

        # Verificar que cache foi atualizado
        cache = manager.get_cache(0)
        self.assertIsNotNone(cache)

    def test_kv_cache_clear(self):
        """Testa limpeza de cache."""
        manager = KVCacheManager(
            batch_size=1,
            max_seq_len=128,
            num_layers=2,
            num_kv_heads=2,
            head_dim=32,
            device="cpu"
        )

        # Atualizar cache
        k = Tensor([1, 10, 2, 32], device="cpu")
        k.fill(1.0)
        v = Tensor([1, 10, 2, 32], device="cpu")
        v.fill(2.0)
        manager.update_cache(layer_idx=0, k=k, v=v, cache_position=0)

        # Limpar
        manager.clear()

        # Verificar que caches foram zerados
        cache = manager.get_cache(0)
        self.assertIsNotNone(cache)
        # Os valores devem ser 0 após clear

    def test_kv_cache_reset(self):
        """Testa reset do gerenciador."""
        manager = KVCacheManager(
            batch_size=1,
            max_seq_len=128,
            num_layers=2,
            num_kv_heads=2,
            head_dim=32,
            device="cpu"
        )

        # Resetar com novos parâmetros
        manager.reset(new_batch_size=2, new_max_seq_len=256)

        self.assertEqual(manager.batch_size, 2)
        self.assertEqual(manager.max_seq_len, 256)
        self.assertTrue(manager.is_initialized)

    def test_kv_cache_memory_usage(self):
        """Testa cálculo de uso de memória."""
        manager = KVCacheManager(
            batch_size=2,
            max_seq_len=512,
            num_layers=4,
            num_kv_heads=8,
            head_dim=128,
            device="cpu"
        )

        stats = manager.get_memory_usage()

        self.assertIn("batch_size", stats)
        self.assertIn("max_seq_len", stats)
        self.assertIn("num_layers", stats)
        self.assertIn("num_kv_heads", stats)
        self.assertIn("head_dim", stats)
        self.assertIn("total_elements", stats)
        self.assertIn("memory_bytes", stats)
        self.assertIn("memory_mb", stats)

        # Verificar cálculos
        expected_elements = 2 * 512 * 8 * 128 * 4 * 2  # batch * seq * kv_heads * head_dim * layers * 2 (K e V)
        self.assertEqual(stats["total_elements"], expected_elements)

    def test_kv_cache_device(self):
        """Testa suporte a diferentes dispositivos."""
        # CPU
        manager_cpu = KVCacheManager(
            batch_size=1, max_seq_len=64, num_layers=1,
            num_kv_heads=2, head_dim=32, device="cpu"
        )
        self.assertEqual(manager_cpu.device, "cpu")

        # CUDA (se disponível)
        try:
            manager_cuda = KVCacheManager(
                batch_size=1, max_seq_len=64, num_layers=1,
                num_kv_heads=2, head_dim=32, device="cuda"
            )
            self.assertEqual(manager_cuda.device, "cuda")
        except Exception:
            # CUDA não disponível - comportamento aceitável
            pass


class TestMemoryManager(unittest.TestCase):
    """Testes para MemoryManager."""

    def test_memory_manager_creation(self):
        """Testa criação do MemoryManager."""
        manager = MemoryManager(device="cpu", max_memory_mb=512.0)

        self.assertEqual(manager.device, "cpu")
        self.assertEqual(manager.max_memory_mb, 512.0)

    def test_memory_manager_allocate(self):
        """Testa alocação de tensor."""
        manager = MemoryManager(device="cpu", max_memory_mb=512.0)

        tensor = manager.allocate("test_tensor", [100, 100])

        self.assertIsNotNone(tensor)
        self.assertEqual(tensor.shape, (100, 100))
        self.assertTrue(manager.contains("test_tensor"))

    def test_memory_manager_allocate_multiple(self):
        """Testa alocação de múltiplos tensores."""
        manager = MemoryManager(device="cpu", max_memory_mb=512.0)

        t1 = manager.allocate("tensor1", [50, 50])
        t2 = manager.allocate("tensor2", [100, 100])
        t3 = manager.allocate("tensor3", [25, 25])

        self.assertIsNotNone(t1)
        self.assertIsNotNone(t2)
        self.assertIsNotNone(t3)

        self.assertEqual(manager.list_tensors(), ["tensor1", "tensor2", "tensor3"])

    def test_memory_manager_allocate_duplicate(self):
        """Testa alocação com nome duplicado."""
        manager = MemoryManager(device="cpu", max_memory_mb=512.0)

        manager.allocate("tensor", [50, 50])

        # Tentar alocar com mesmo nome deve falhar
        with self.assertRaises(ValueError):
            manager.allocate("tensor", [100, 100])

    def test_memory_manager_allocate_exceeds_limit(self):
        """Testa alocação que excede limite de memória."""
        # Limite muito pequeno
        manager = MemoryManager(device="cpu", max_memory_mb=0.001)

        # Tentar alocar tensor grande
        with self.assertRaises(MemoryError):
            manager.allocate("big_tensor", [1000, 1000])

    def test_memory_manager_free(self):
        """Testa liberação de tensor."""
        manager = MemoryManager(device="cpu", max_memory_mb=512.0)

        tensor = manager.allocate("test_tensor", [50, 50])
        self.assertTrue(manager.contains("test_tensor"))

        # Liberar
        result = manager.free("test_tensor")

        self.assertTrue(result)
        self.assertFalse(manager.contains("test_tensor"))

    def test_memory_manager_free_nonexistent(self):
        """Testa liberação de tensor inexistente."""
        manager = MemoryManager(device="cpu", max_memory_mb=512.0)

        result = manager.free("nonexistent_tensor")

        self.assertFalse(result)

    def test_memory_manager_free_all(self):
        """Testa liberação de todos os tensores."""
        manager = MemoryManager(device="cpu", max_memory_mb=512.0)

        manager.allocate("tensor1", [50, 50])
        manager.allocate("tensor2", [100, 100])
        manager.allocate("tensor3", [25, 25])

        count = manager.free_all()

        self.assertEqual(count, 3)
        self.assertEqual(len(manager.list_tensors()), 0)

    def test_memory_manager_get(self):
        """Testa obtenção de tensor."""
        manager = MemoryManager(device="cpu", max_memory_mb=512.0)

        tensor = manager.allocate("test_tensor", [50, 50])

        retrieved = manager.get("test_tensor")

        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.shape, (50, 50))

    def test_memory_manager_get_nonexistent(self):
        """Testa obtenção de tensor inexistente."""
        manager = MemoryManager(device="cpu", max_memory_mb=512.0)

        tensor = manager.get("nonexistent_tensor")

        self.assertIsNone(tensor)

    def test_memory_manager_allocated_memory(self):
        """Testa cálculo de memória alocada."""
        manager = MemoryManager(device="cpu", max_memory_mb=512.0)

        # Alocar tensor de 100x100 float32 = 40000 bytes = ~0.038 MB
        manager.allocate("tensor", [100, 100])

        allocated = manager.get_allocated_memory_mb()

        self.assertGreater(allocated, 0)
        self.assertLess(allocated, 1.0)  # Menor que 1 MB

    def test_memory_manager_available_memory(self):
        """Testa cálculo de memória disponível."""
        manager = MemoryManager(device="cpu", max_memory_mb=512.0)

        initial_available = manager.get_available_memory_mb()

        # Alocar algum tensor
        manager.allocate("tensor", [100, 100])

        after_available = manager.get_available_memory_mb()

        # Memória disponível deve diminuir
        self.assertLess(after_available, initial_available)

    def test_memory_manager_stats(self):
        """Testa estatísticas de memória."""
        manager = MemoryManager(device="cpu", max_memory_mb=512.0)

        manager.allocate("tensor1", [50, 50])
        manager.allocate("tensor2", [100, 100])

        stats = manager.get_memory_stats()

        self.assertIn("device", stats)
        self.assertIn("max_memory_mb", stats)
        self.assertIn("allocated_memory_mb", stats)
        self.assertIn("available_memory_mb", stats)
        self.assertIn("num_tensors", stats)
        self.assertIn("tensors", stats)

        self.assertEqual(stats["device"], "cpu")
        self.assertEqual(stats["max_memory_mb"], 512.0)
        self.assertEqual(stats["num_tensors"], 2)

    def test_memory_manager_resize(self):
        """Testa redimensionamento de tensor."""
        manager = MemoryManager(device="cpu", max_memory_mb=512.0)

        tensor = manager.allocate("tensor", [50, 50])

        # Redimensionar
        new_tensor = manager.resize("tensor", [100, 100])

        self.assertIsNotNone(new_tensor)
        self.assertEqual(new_tensor.shape, (100, 100))

    def test_memory_manager_resize_nonexistent(self):
        """Testa redimensionamento de tensor inexistente."""
        manager = MemoryManager(device="cpu", max_memory_mb=512.0)

        result = manager.resize("nonexistent", [50, 50])

        self.assertIsNone(result)

    def test_memory_manager_contains(self):
        """Testa verificação de existência."""
        manager = MemoryManager(device="cpu", max_memory_mb=512.0)

        self.assertFalse(manager.contains("tensor"))

        manager.allocate("tensor", [50, 50])

        self.assertTrue(manager.contains("tensor"))

    def test_memory_manager_list_tensors(self):
        """Testa listagem de tensores."""
        manager = MemoryManager(device="cpu", max_memory_mb=512.0)

        manager.allocate("tensor1", [50, 50])
        manager.allocate("tensor2", [100, 100])

        tensors = manager.list_tensors()

        self.assertEqual(len(tensors), 2)
        self.assertIn("tensor1", tensors)
        self.assertIn("tensor2", tensors)


class TestEdgeCases(unittest.TestCase):
    """Testes para edge cases."""

    def test_kv_cache_zero_batch_size(self):
        """Testa KVCacheManager com batch size zero."""
        manager = KVCacheManager(
            batch_size=0,
            max_seq_len=128,
            num_layers=1,
            num_kv_heads=2,
            head_dim=32,
            device="cpu"
        )

        self.assertEqual(manager.batch_size, 0)
        self.assertTrue(manager.is_initialized)

    def test_kv_cache_single_element(self):
        """Testa KVCacheManager com elementos mínimos."""
        manager = KVCacheManager(
            batch_size=1,
            max_seq_len=1,
            num_layers=1,
            num_kv_heads=1,
            head_dim=1,
            device="cpu"
        )

        cache = manager.get_cache(0)
        self.assertIsNotNone(cache)

    def test_memory_manager_zero_max_memory(self):
        """Testa MemoryManager com memória máxima zero."""
        manager = MemoryManager(device="cpu", max_memory_mb=0.0)

        # Não deve conseguir alocar nada
        with self.assertRaises(MemoryError):
            manager.allocate("tensor", [10, 10])

    def test_memory_manager_very_large_allocation(self):
        """Testa alocação muito grande."""
        manager = MemoryManager(device="cpu", max_memory_mb=1024.0)

        # Alocar tensor grande
        tensor = manager.allocate("big_tensor", [1000, 1000])

        self.assertIsNotNone(tensor)
        self.assertEqual(tensor.shape, (1000, 1000))


if __name__ == "__main__":
    unittest.main()
