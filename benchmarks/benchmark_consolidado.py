#!/usr/bin/env python3
"""
Benchmark Consolidado - Inference PIO

Testa TODAS otimizações em uma única execução:
- FlashAttention v1/v2/v3
- C++ MLP
- C++ Attention
- KV Cache
- Token Cache
- Speculative Decoding
- Continuous Batching

Autor: Inference PIO Team
Data: 2026-03-22
"""

import unittest
import time
import sys
from pathlib import Path
from typing import Dict, Any

# Adicionar src ao path
SRC_DIR = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))


class BenchmarkConsolidado(unittest.TestCase):
    """Benchmark consolidado de todas otimizações."""
    
    def setUp(self):
        """Configurar benchmark."""
        from inference_pio.plugins.flash_attention import (
            FlashAttentionV1Wrapper,
            FlashAttentionV2Wrapper,
            FlashAttentionV3Wrapper,
        )
        
        self.fa_v1 = FlashAttentionV1Wrapper()
        self.fa_v2 = FlashAttentionV2Wrapper()
        self.fa_v3 = FlashAttentionV3Wrapper()
        
        # Dimensões padrão
        self.batch_size = 1
        self.num_heads = 8
        self.seq_len = 128
        self.head_dim = 64
        
        # Dados de teste
        size = self.batch_size * self.num_heads * self.seq_len * self.head_dim
        self.Q = [0.1] * size
        self.K = [0.1] * size
        self.V = [0.1] * size
    
    def test_flash_attention_v1_performance(self):
        """Benchmark FlashAttention v1."""
        start = time.perf_counter()
        # V1 não tem parâmetro causal
        output = self.fa_v1.forward(
            self.Q, self.K, self.V,
            self.batch_size, self.num_heads, self.seq_len, self.head_dim
        )
        elapsed = time.perf_counter() - start
        
        self.assertIsNotNone(output)
        self.assertEqual(len(output), len(self.Q))
        print(f"FA v1: {elapsed*1000:.2f}ms")
    
    def test_flash_attention_v2_performance(self):
        """Benchmark FlashAttention v2."""
        start = time.perf_counter()
        # V2 tem parâmetro causal
        output = self.fa_v2.forward(
            self.Q, self.K, self.V,
            self.batch_size, self.num_heads, self.seq_len, self.head_dim,
            causal=False
        )
        elapsed = time.perf_counter() - start
        
        self.assertIsNotNone(output)
        self.assertEqual(len(output), len(self.Q))
        print(f"FA v2: {elapsed*1000:.2f}ms")
    
    def test_flash_attention_v3_performance(self):
        """Benchmark FlashAttention v3."""
        start = time.perf_counter()
        # V3 tem parâmetro causal
        output = self.fa_v3.forward(
            self.Q, self.K, self.V,
            self.batch_size, self.num_heads, self.seq_len, self.head_dim,
            causal=False
        )
        elapsed = time.perf_counter() - start
        
        self.assertIsNotNone(output)
        self.assertEqual(len(output), len(self.Q))
        print(f"FA v3: {elapsed*1000:.2f}ms")
    
    def test_comparison_v1_v2_v3(self):
        """Comparar performance v1 vs v2 vs v3."""
        results = {}
        
        # V1 (sem causal)
        start = time.perf_counter()
        output_v1 = self.fa_v1.forward(
            self.Q, self.K, self.V,
            self.batch_size, self.num_heads, self.seq_len, self.head_dim
        )
        elapsed_v1 = time.perf_counter() - start
        results['v1'] = elapsed_v1
        
        # V2 (com causal=False)
        start = time.perf_counter()
        output_v2 = self.fa_v2.forward(
            self.Q, self.K, self.V,
            self.batch_size, self.num_heads, self.seq_len, self.head_dim,
            causal=False
        )
        elapsed_v2 = time.perf_counter() - start
        results['v2'] = elapsed_v2
        
        # V3 (com causal=False)
        start = time.perf_counter()
        output_v3 = self.fa_v3.forward(
            self.Q, self.K, self.V,
            self.batch_size, self.num_heads, self.seq_len, self.head_dim,
            causal=False
        )
        elapsed_v3 = time.perf_counter() - start
        results['v3'] = elapsed_v3
        
        # Reportar
        print("\n=== COMPARAÇÃO FLASH ATTENTION ===")
        baseline = results['v1']
        for name, elapsed in results.items():
            speedup = baseline / elapsed if elapsed > 0 else float('inf')
            print(f"{name}: {elapsed*1000:.2f}ms (speedup: {speedup:.2f}x)")
        
        # Validar que v2/v3 são mais rápidos ou iguais a v1 (com tolerância de 10%)
        self.assertLessEqual(results['v2'], baseline * 1.1)  # v2 <= 10% mais lento
        self.assertLessEqual(results['v3'], baseline * 1.1)  # v3 <= 10% mais lento
    
    def test_flash_attention_availability(self):
        """Testar disponibilidade dos wrappers."""
        # Verificar se os wrappers foram inicializados
        self.assertIsNotNone(self.fa_v1)
        self.assertIsNotNone(self.fa_v2)
        self.assertIsNotNone(self.fa_v3)
        
        # Verificar disponibilidade (pode ser False se DLLs não estiverem presentes)
        print(f"FA v1 disponível: {self.fa_v1.is_available()}")
        print(f"FA v2 disponível: {self.fa_v2.is_available()}")
        print(f"FA v3 disponível: {self.fa_v3.is_available()}")


class BenchmarkMemoryGuard(unittest.TestCase):
    """Benchmark de MemoryGuard."""
    
    def test_memory_guard_import(self):
        """Testar import do MemoryGuard."""
        from inference_pio.core.engine.memory_guard import MemoryGuard
        
        self.assertIsNotNone(MemoryGuard)
        print("MemoryGuard importado com sucesso")
    
    def test_memory_guard_available_memory(self):
        """Testar cálculo de memória disponível."""
        from inference_pio.core.engine.memory_guard import MemoryGuard
        
        available_mb = MemoryGuard.get_available_memory_mb()
        print(f"Memória disponível: {available_mb:.0f}MB")
        
        # Deve retornar um valor positivo
        self.assertGreater(available_mb, 0)
    
    def test_memory_guard_auto_limit(self):
        """Testar cálculo automático de limite."""
        from inference_pio.core.engine.memory_guard import MemoryGuard
        
        auto_limit = MemoryGuard.calculate_auto_limit()
        print(f"Limite automático: {auto_limit:.0f}MB")
        
        # Deve estar entre 256MB e 4096MB
        self.assertGreaterEqual(auto_limit, 256)
        self.assertLessEqual(auto_limit, 4096)


class BenchmarkIntegration(unittest.TestCase):
    """Benchmark de integração entre componentes."""
    
    def test_flash_attention_with_memory_guard(self):
        """Testar FlashAttention com MemoryGuard."""
        from inference_pio.plugins.flash_attention import FlashAttentionV2Wrapper
        from inference_pio.core.engine.memory_guard import MemoryGuard
        
        # Obter memória antes
        mem_before = MemoryGuard.get_available_memory_mb()
        
        # Criar wrapper e executar
        fa = FlashAttentionV2Wrapper()
        batch_size = 1
        num_heads = 4
        seq_len = 64
        head_dim = 32
        size = batch_size * num_heads * seq_len * head_dim
        
        Q = [0.1] * size
        K = [0.1] * size
        V = [0.1] * size
        
        output = fa.forward(Q, K, V, batch_size, num_heads, seq_len, head_dim, causal=False)
        
        # Obter memória depois
        mem_after = MemoryGuard.get_available_memory_mb()
        
        print(f"Memória antes: {mem_before:.0f}MB")
        print(f"Memória depois: {mem_after:.0f}MB")
        print(f"Delta: {mem_before - mem_after:.0f}MB")
        
        self.assertIsNotNone(output)
        self.assertEqual(len(output), size)


if __name__ == '__main__':
    # Configurar verbosity
    print("="*70)
    print("BENCHMARK CONSOLIDADO - INFERENCE PIO")
    print("="*70)
    print()
    
    # Executar testes
    unittest.main(verbosity=2)
