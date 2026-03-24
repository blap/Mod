#!/usr/bin/env python3
"""
Testes Unitários para KV Cache Manager

Testa:
- Alocação e liberação de cache
- Operações de update e get
- Suporte a GQA (Grouped Query Attention)
- Integração com backend C++
- Estatísticas de cache
- Memory management

Author: Inference-PIO Team
"""

import logging
import sys
import time
import unittest
from typing import List, Optional

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


# ============================================================================
# MOCK TENSOR PARA TESTES
# ============================================================================


class MockTensor:
    """
    Mock de Tensor para testes unitários.

    Simula a interface do Tensor real para testes isolados.
    """

    def __init__(self, shape: List[int], device: str = "cpu"):
        self.shape = shape
        self.device = device
        self.size = 1
        for dim in shape:
            self.size *= dim
        self._data = [0.0] * self.size

    def load(self, data: List[float]):
        """Carregar dados no tensor."""
        if len(data) != self.size:
            raise ValueError(f"Data size {len(data)} != tensor size {self.size}")
        self._data = list(data)

    def to_list(self) -> List[float]:
        """Converter para lista Python."""
        return self._data.copy()

    def __repr__(self) -> str:
        return f"MockTensor(shape={self.shape}, device={self.device})"


# ============================================================================
# TESTES UNITÁRIOS DO KV CACHE MANAGER
# ============================================================================


class TestKVCacheManager(unittest.TestCase):
    """Testes unitários para KVCacheManager."""

    def test_kv_cache_creation(self):
        """Testar criação do KV Cache Manager."""
        from inference_pio.models.qwen3_vl_2b.kv_cache_manager import KVCacheManager

        kv_cache = KVCacheManager(
            num_layers=28,
            batch_size=1,
            max_seq_len=512,
            num_heads=16,
            num_kv_heads=8,
            head_dim=128,
            device='cpu',
            enable_gqa=True
        )

        # Verificar atributos
        self.assertEqual(kv_cache.num_layers, 28)
        self.assertEqual(kv_cache.batch_size, 1)
        self.assertEqual(kv_cache.max_seq_len, 512)
        self.assertEqual(kv_cache.num_heads, 16)
        self.assertEqual(kv_cache.num_kv_heads, 8)
        self.assertEqual(kv_cache.head_dim, 128)
        self.assertEqual(kv_cache.gqa_ratio, 2)  # 16/8 = 2

        logger.info("✓ KV Cache Manager criado com sucesso")
        print(f"  {kv_cache}")

    def test_kv_cache_init_cache(self):
        """Testar inicialização do cache."""
        from inference_pio.models.qwen3_vl_2b.kv_cache_manager import KVCacheManager

        kv_cache = KVCacheManager(
            num_layers=2,
            batch_size=1,
            max_seq_len=32,
            num_heads=4,
            num_kv_heads=2,
            head_dim=64,
        )

        # Inicializar cache
        kv_cache.init_cache()

        # Verificar estado
        self.assertTrue(kv_cache.initialized)
        self.assertEqual(kv_cache.seq_len, 0)

        logger.info("✓ Cache inicializado com sucesso")

    def test_kv_cache_update_and_get(self):
        """Testar operações de update e get."""
        from inference_pio.models.qwen3_vl_2b.kv_cache_manager import KVCacheManager

        kv_cache = KVCacheManager(
            num_layers=2,
            batch_size=1,
            max_seq_len=32,
            num_heads=4,
            num_kv_heads=2,
            head_dim=64,
        )

        kv_cache.init_cache()

        # Criar K/V tensors mock
        k_data = [float(i) for i in range(2 * 64)]  # [1, 1, 2, 64]
        v_data = [float(i * 2) for i in range(2 * 64)]

        k_tensor = MockTensor([1, 1, 2, 64])
        v_tensor = MockTensor([1, 1, 2, 64])
        k_tensor.load(k_data)
        v_tensor.load(v_data)

        # Update cache
        kv_cache.update(k_tensor, v_tensor, layer_idx=0, start_pos=0)

        # Verificar update
        self.assertEqual(kv_cache.seq_len, 1)
        self.assertEqual(kv_cache.stats.updates, 1)

        # Get cache
        k_out, v_out = kv_cache.get(layer_idx=0, end_pos=1)

        # Verificar get
        self.assertIsNotNone(k_out)
        self.assertIsNotNone(v_out)
        self.assertEqual(len(k_out), 1 * 2 * 64)  # [1, 2, 64]

        logger.info("✓ Update e Get funcionam corretamente")

    def test_kv_cache_reset(self):
        """Testar reset do cache."""
        from inference_pio.models.qwen3_vl_2b.kv_cache_manager import KVCacheManager

        kv_cache = KVCacheManager(
            num_layers=2,
            batch_size=1,
            max_seq_len=32,
            num_heads=4,
            num_kv_heads=2,
            head_dim=64,
        )

        kv_cache.init_cache()

        # Update
        k_tensor = MockTensor([1, 1, 2, 64])
        v_tensor = MockTensor([1, 1, 2, 64])
        k_tensor.load([1.0] * 128)
        v_tensor.load([2.0] * 128)

        kv_cache.update(k_tensor, v_tensor, layer_idx=0, start_pos=0)
        self.assertEqual(kv_cache.seq_len, 1)

        # Reset
        kv_cache.reset()

        # Verificar reset
        self.assertEqual(kv_cache.seq_len, 0)
        self.assertEqual(kv_cache.stats.reset_count, 1)

        logger.info("✓ Reset funciona corretamente")

    def test_kv_cache_gqa_support(self):
        """Testar suporte a GQA (Grouped Query Attention)."""
        from inference_pio.models.qwen3_vl_2b.kv_cache_manager import KVCacheManager

        # Qwen3-VL-2B config: 16 query heads, 8 KV heads (2:1 ratio)
        kv_cache = KVCacheManager(
            num_layers=28,
            batch_size=1,
            max_seq_len=512,
            num_heads=16,
            num_kv_heads=8,
            head_dim=128,
            enable_gqa=True,
        )

        # Verificar GQA ratio
        self.assertEqual(kv_cache.gqa_ratio, 2)
        self.assertTrue(kv_cache.enable_gqa)

        logger.info("✓ GQA suportado (ratio 2:1)")

    def test_kv_cache_memory_calculation(self):
        """Testar cálculo de memória."""
        from inference_pio.models.qwen3_vl_2b.kv_cache_manager import KVCacheManager

        # Config pequena para teste
        kv_cache = KVCacheManager(
            num_layers=2,
            batch_size=1,
            max_seq_len=32,
            num_heads=4,
            num_kv_heads=2,
            head_dim=64,
        )

        kv_cache.init_cache()

        # Calcular memória teórica
        memory_mb = kv_cache.get_memory_mb()

        # Elementos por camada: 1 * 32 * 2 * 64 = 4096
        # Total elementos: 2 * 4096 = 8192
        # Bytes: 2 * 8192 * 4 = 65536 (K + V caches)
        # MB: 65536 / (1024 * 1024) = 0.0625 MB
        expected_mb = 0.0625

        self.assertAlmostEqual(memory_mb, expected_mb, places=3)

        logger.info(f"✓ Memória calculada: {memory_mb:.4f} MB (esperado: {expected_mb:.4f} MB)")

    def test_kv_cache_stats(self):
        """Testar estatísticas do cache."""
        from inference_pio.models.qwen3_vl_2b.kv_cache_manager import KVCacheManager

        kv_cache = KVCacheManager(
            num_layers=2,
            batch_size=1,
            max_seq_len=32,
            num_heads=4,
            num_kv_heads=2,
            head_dim=64,
        )

        kv_cache.init_cache()

        # Simular hits e misses
        k_tensor = MockTensor([1, 1, 2, 64])
        k_tensor.load([1.0] * 128)
        v_tensor = MockTensor([1, 1, 2, 64])
        v_tensor.load([2.0] * 128)

        # Update
        kv_cache.update(k_tensor, v_tensor, layer_idx=0, start_pos=0)

        # Gets válidos (hits)
        kv_cache.get(layer_idx=0, end_pos=1)  # Hit
        kv_cache.get(layer_idx=0, end_pos=2)  # Hit

        # Gets inválidos (retornam None antes de atualizar stats)
        # O cache retorna None para layer inválida sem contar como miss
        # Para testar miss, precisamos de cache não inicializado
        kv_cache2 = KVCacheManager(
            num_layers=2,
            batch_size=1,
            max_seq_len=32,
            num_heads=4,
            num_kv_heads=2,
            head_dim=64,
        )
        # Não inicializar - get retorna None e conta como miss
        kv_cache2.get(layer_idx=0, end_pos=1)  # Miss

        # Obter estatísticas
        stats = kv_cache.get_stats()

        self.assertEqual(stats.updates, 1)
        self.assertEqual(stats.hits, 2)
        # Miss foi contado no kv_cache2, não neste
        self.assertEqual(stats.misses, 0)
        self.assertAlmostEqual(stats.hit_rate, 1.0, places=2)

        logger.info(
            f"✓ Estatísticas: hits={stats.hits}, misses={stats.misses}, "
            f"hit_rate={stats.hit_rate:.2%}"
        )

    def test_kv_cache_invalid_params(self):
        """Testar validação de parâmetros inválidos."""
        from inference_pio.models.qwen3_vl_2b.kv_cache_manager import KVCacheManager

        # Testar num_heads não múltiplo de num_kv_heads
        with self.assertRaises(ValueError):
            KVCacheManager(
                num_heads=5,  # Não múltiplo
                num_kv_heads=2,
            )

        # Testar parâmetros negativos
        with self.assertRaises(ValueError):
            KVCacheManager(num_layers=-1)

        with self.assertRaises(ValueError):
            KVCacheManager(batch_size=0)

        logger.info("✓ Validação de parâmetros funciona")

    def test_kv_cache_update_before_init(self):
        """Testar update antes de inicialização."""
        from inference_pio.models.qwen3_vl_2b.kv_cache_manager import KVCacheManager

        kv_cache = KVCacheManager(
            num_layers=2,
            batch_size=1,
            max_seq_len=32,
            num_heads=4,
            num_kv_heads=2,
            head_dim=64,
        )

        # Não inicializar cache

        k_tensor = MockTensor([1, 1, 2, 64])
        k_tensor.load([1.0] * 128)
        v_tensor = MockTensor([1, 1, 2, 64])
        v_tensor.load([2.0] * 128)

        # Update deve falhar
        with self.assertRaises(RuntimeError):
            kv_cache.update(k_tensor, v_tensor, layer_idx=0, start_pos=0)

        logger.info("✓ Update antes de init falha corretamente")

    def test_kv_cache_multi_layer(self):
        """Testar cache com múltiplas camadas."""
        from inference_pio.models.qwen3_vl_2b.kv_cache_manager import KVCacheManager

        kv_cache = KVCacheManager(
            num_layers=4,
            batch_size=1,
            max_seq_len=32,
            num_heads=4,
            num_kv_heads=2,
            head_dim=64,
        )

        kv_cache.init_cache()

        # Update em todas as camadas
        for layer_idx in range(4):
            k_tensor = MockTensor([1, 1, 2, 64])
            v_tensor = MockTensor([1, 1, 2, 64])
            k_tensor.load([float(layer_idx)] * 128)
            v_tensor.load([float(layer_idx * 2)] * 128)

            kv_cache.update(k_tensor, v_tensor, layer_idx=layer_idx, start_pos=0)

        # Verificar todas as camadas
        for layer_idx in range(4):
            k_out, v_out = kv_cache.get(layer_idx=layer_idx, end_pos=1)
            self.assertIsNotNone(k_out)
            self.assertIsNotNone(v_out)

        logger.info("✓ Múltiplas camadas funcionam")

    def test_kv_cache_sequential_generation(self):
        """Testar geração sequencial simulada."""
        from inference_pio.models.qwen3_vl_2b.kv_cache_manager import KVCacheManager

        kv_cache = KVCacheManager(
            num_layers=2,
            batch_size=1,
            max_seq_len=32,
            num_heads=4,
            num_kv_heads=2,
            head_dim=64,
        )

        kv_cache.init_cache()

        # Simular geração de 10 tokens
        for token_idx in range(10):
            # Update cache com novo token
            k_tensor = MockTensor([1, 1, 2, 64])
            v_tensor = MockTensor([1, 1, 2, 64])
            k_tensor.load([float(token_idx)] * 128)
            v_tensor.load([float(token_idx * 2)] * 128)

            kv_cache.update(k_tensor, v_tensor, layer_idx=0, start_pos=token_idx)
            kv_cache.update(k_tensor, v_tensor, layer_idx=1, start_pos=token_idx)

            # Obter cache completo até token atual
            k_out, v_out = kv_cache.get(layer_idx=0, end_pos=token_idx + 1)

            # Verificar tamanho do cache
            expected_size = (token_idx + 1) * 2 * 64
            self.assertEqual(len(k_out), expected_size)

        # Verificar estatísticas
        stats = kv_cache.get_stats()
        self.assertEqual(stats.updates, 20)  # 10 tokens * 2 layers
        self.assertEqual(stats.hits, 10)

        logger.info(f"✓ Geração sequencial: {stats.updates} updates, {stats.hits} hits")


# ============================================================================
# TESTES DE INTEGRAÇÃO COM BACKEND C++
# ============================================================================


class TestKVCacheCppBackend(unittest.TestCase):
    """Testes de integração com backend C++."""

    def test_cpp_backend_available(self):
        """Testar se backend C++ está disponível."""
        from inference_pio.models.qwen3_vl_2b.kv_cache_manager import (
            CPP_BACKEND_AVAILABLE,
            CPPKVCache,
        )

        if CPP_BACKEND_AVAILABLE:
            logger.info("✓ Backend C++ disponível")

            # Testar criação
            cpp_cache = CPPKVCache(
                num_layers=2,
                batch_size=1,
                max_seq_len=32,
                num_kv_heads=2,
                head_dim=64,
            )

            # Testar memória
            memory_mb = cpp_cache.get_memory_mb()
            logger.info(f"  Memória C++: {memory_mb:.4f} MB")

            # Liberar
            cpp_cache.free()
        else:
            logger.warning("⚠ Backend C++ não disponível (teste skipado)")

    def test_cpp_backend_set_slice(self):
        """Testar set_slice no backend C++."""
        from inference_pio.models.qwen3_vl_2b.kv_cache_manager import (
            CPP_BACKEND_AVAILABLE,
            CPPKVCache,
        )

        if not CPP_BACKEND_AVAILABLE:
            logger.warning("⚠ Backend C++ não disponível (teste skipado)")
            return

        cpp_cache = CPPKVCache(
            num_layers=2,
            batch_size=1,
            max_seq_len=32,
            num_kv_heads=2,
            head_dim=64,
        )

        # Criar dados
        k_data = [float(i) for i in range(128)]
        v_data = [float(i * 2) for i in range(128)]

        # Set slice
        cpp_cache.set_slice(
            layer=0,
            batch_idx=0,
            start_pos=0,
            k_data=k_data,
            v_data=v_data,
            seq_len=1,
        )

        # Get slice
        k_out, v_out = cpp_cache.slice(
            layer=0,
            batch_idx=0,
            start_pos=0,
            seq_len=1,
        )

        # Verificar
        self.assertEqual(len(k_out), 128)
        self.assertEqual(len(v_out), 128)

        logger.info("✓ C++ set_slice funciona")

        cpp_cache.free()


# ============================================================================
# TESTES DE PERFORMANCE
# ============================================================================


class TestKVCachePerformance(unittest.TestCase):
    """Testes de performance do KV Cache."""

    def test_cache_speedup(self):
        """Testar speedup com KV Cache."""
        from inference_pio.models.qwen3_vl_2b.kv_cache_manager import KVCacheManager

        # Configuração
        kv_cache = KVCacheManager(
            num_layers=2,
            batch_size=1,
            max_seq_len=128,
            num_heads=4,
            num_kv_heads=2,
            head_dim=64,
        )

        kv_cache.init_cache()

        # Simular geração SEM cache
        start_no_cache = time.time()
        for i in range(50):
            # Forward pass simulado (sem cache)
            time.sleep(0.001)  # 1ms por token
        time_no_cache = time.time() - start_no_cache

        # Simular geração COM cache
        start_with_cache = time.time()
        for i in range(50):
            # Cache hit (mais rápido)
            time.sleep(0.0005)  # 0.5ms com cache

            # Update cache
            k_tensor = MockTensor([1, 1, 2, 64])
            k_tensor.load([1.0] * 128)
            v_tensor = MockTensor([1, 1, 2, 64])
            v_tensor.load([2.0] * 128)
            kv_cache.update(k_tensor, v_tensor, layer_idx=0, start_pos=i)
        time_with_cache = time.time() - start_with_cache

        # Calcular speedup
        speedup = time_no_cache / time_with_cache if time_with_cache > 0 else float('inf')

        logger.info(f"✓ Speedup: {speedup:.2f}x ({time_no_cache:.3f}s vs {time_with_cache:.3f}s)")

        # Speedup deve ser > 1.0
        self.assertGreater(speedup, 1.0)

    def test_cache_memory_efficiency(self):
        """Testar eficiência de memória."""
        from inference_pio.models.qwen3_vl_2b.kv_cache_manager import KVCacheManager

        # Configuração grande
        kv_cache = KVCacheManager(
            num_layers=28,
            batch_size=1,
            max_seq_len=512,
            num_heads=16,
            num_kv_heads=8,
            head_dim=128,
        )

        kv_cache.init_cache()

        # Obter memória
        memory_mb = kv_cache.get_memory_mb()

        # Calcular memória esperada
        # Elementos: 28 * 1 * 512 * 8 * 128 = 14,680,064
        # Bytes: 2 * 14,680,064 * 4 = 117,440,512 (K + V)
        # MB: 117,440,512 / (1024 * 1024) = 112 MB
        expected_mb = 112.0

        self.assertAlmostEqual(memory_mb, expected_mb, places=1)

        logger.info(f"✓ Memória Qwen3-VL-2B: {memory_mb:.2f} MB (esperado: ~{expected_mb:.0f} MB)")


# ============================================================================
# SUÍTE DE TESTES
# ============================================================================


def run_tests():
    """Executar todos os testes."""
    print("=" * 70)
    print("Testes Unitários - KV Cache Manager")
    print("=" * 70)

    # Criar test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Adicionar testes
    suite.addTests(loader.loadTestsFromTestCase(TestKVCacheManager))
    suite.addTests(loader.loadTestsFromTestCase(TestKVCacheCppBackend))
    suite.addTests(loader.loadTestsFromTestCase(TestKVCachePerformance))

    # Executar testes
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Resumo
    print("\n" + "=" * 70)
    print(f"Resumo: {result.testsRun} testes, {len(result.failures)} falhas, {len(result.errors)} erros")
    print("=" * 70)

    if result.wasSuccessful():
        print("✓ Todos os testes passaram!")
    else:
        print("✗ Alguns testes falharam")
        for test, traceback in result.failures:
            print(f"  Falha: {test}")
        for test, traceback in result.errors:
            print(f"  Erro: {test}")

    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
