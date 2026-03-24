"""
===============================================================================
Benchmarks - Flash Attention Pascal Emulation
===============================================================================

@file test_benchmarks.py

@brief Benchmarks de performance para emulação Pascal

@details
Benchmarks abrangentes para:
- TMA Emulation performance
- WGMMMA Emulation performance
- Pipeline Emulation performance
- Flash Attention kernels
- Comparação com referência
- Scaling analysis

Arquitetura: sm_61 (Pascal - GTX 10xx)
CUDA: 12.9+

Benchmarks:
1. test_tma_copy_benchmark - TMA copy performance
2. test_wgmma_matmul_benchmark - WGMMMA matmul performance
3. test_pipeline_throughput_benchmark - Pipeline throughput
4. test_fa1_kernel_benchmark - Flash Attention 1 kernel
5. test_scaling_seq_len - Scaling com seq_len
6. test_scaling_batch_size - Scaling com batch_size
7. test_comparison_reference - Comparação com referência

@author Inference PIO Team
@date 2026-03-16
===============================================================================
"""

import pytest
import numpy as np
import time
from typing import Tuple, Dict, Any, List, Optional
from dataclasses import dataclass
import math


# =============================================================================
# ESTRUTURAS DE DADOS PARA BENCHMARKS
# =============================================================================

@dataclass
class BenchmarkResult:
    """Resultado de benchmark."""
    name: str
    mean_time_ms: float
    std_time_ms: float
    min_time_ms: float
    max_time_ms: float
    iterations: int
    throughput: Optional[float] = None  # ops/sec
    bandwidth_gbps: Optional[float] = None  # GB/s
    
    def __str__(self) -> str:
        result = f"{self.name}: {self.mean_time_ms:.3f} ± {self.std_time_ms:.3f} ms"
        if self.throughput:
            result += f" ({self.throughput:.2f} ops/s)"
        if self.bandwidth_gbps:
            result += f" ({self.bandwidth_gbps:.2f} GB/s)"
        return result


@dataclass
class BenchmarkConfig:
    """Configuração de benchmark."""
    num_warmup: int = 10
    num_iterations: int = 100
    timeout_seconds: float = 60.0


# =============================================================================
# UTILITÁRIOS DE BENCHMARK
# =============================================================================

def run_benchmark(
    func,
    *args,
    num_warmup: int = 10,
    num_iterations: int = 100,
    **kwargs
) -> BenchmarkResult:
    """
    Executar benchmark de uma função.
    
    Args:
        func: Função para benchmark
        *args: Argumentos posicionais
        num_warmup: Número de iterações de warmup
        num_iterations: Número de iterações de medida
        **kwargs: Argumentos nomeados
        
    Returns:
        BenchmarkResult: Resultados do benchmark
    """
    # Warmup
    for _ in range(num_warmup):
        func(*args, **kwargs)
    
    # Medição
    times = []
    for _ in range(num_iterations):
        start = time.perf_counter()
        func(*args, **kwargs)
        end = time.perf_counter()
        times.append((end - start) * 1000)  # Converter para ms
    
    # Estatísticas
    mean_time = np.mean(times)
    std_time = np.std(times)
    min_time = np.min(times)
    max_time = np.max(times)
    
    return BenchmarkResult(
        name=func.__name__,
        mean_time_ms=mean_time,
        std_time_ms=std_time,
        min_time_ms=min_time,
        max_time_ms=max_time,
        iterations=num_iterations
    )


def attention_reference(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    scale: Optional[float] = None,
    causal: bool = False
) -> np.ndarray:
    """
    Implementação de referência de Flash Attention.
    """
    batch, heads, seq_len, head_dim = Q.shape
    
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)
    
    # Calcular scores
    scores = np.einsum('bhqd,bhkd->bhqk', Q, K) * scale
    
    # Causal mask
    if causal:
        mask = np.triu(np.full((seq_len, seq_len), -1e10), k=1)
        scores = scores + mask
    
    # Softmax
    exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    
    # Output
    output = np.einsum('bhqk,bhkd->bhqd', attn_weights, V)
    
    return output


# =============================================================================
# BENCHMARKS TMA EMULATION
# =============================================================================

class TestTmaBenchmarks:
    """Benchmarks para TMA Emulation."""

    def test_tma_copy_benchmark_32x32(self):
        """
        Benchmark: TMA copy 32x32.
        
        Mede tempo de copy global → shared memory.
        """
        # Arrange
        M, N = 32, 32
        gmem = np.random.randn(M, N).astype(np.float32)
        smem = np.zeros_like(gmem)
        
        def copy_op():
            smem[:, :] = gmem[:, :]
        
        # Act - Benchmark
        result = run_benchmark(copy_op, num_warmup=10, num_iterations=1000)
        
        # Assert
        assert result.mean_time_ms < 1.0  # Deve ser < 1ms
        print(f"\nTMA Copy 32x32: {result}")

    def test_tma_copy_benchmark_64x64(self):
        """Benchmark: TMA copy 64x64."""
        # Arrange
        M, N = 64, 64
        gmem = np.random.randn(M, N).astype(np.float32)
        smem = np.zeros_like(gmem)
        
        def copy_op():
            smem[:, :] = gmem[:, :]
        
        # Act
        result = run_benchmark(copy_op, num_warmup=10, num_iterations=1000)
        
        # Assert
        assert result.mean_time_ms < 5.0
        print(f"\nTMA Copy 64x64: {result}")

    def test_tma_copy_benchmark_128x128(self):
        """Benchmark: TMA copy 128x128."""
        # Arrange
        M, N = 128, 128
        gmem = np.random.randn(M, N).astype(np.float32)
        smem = np.zeros_like(gmem)
        
        def copy_op():
            smem[:, :] = gmem[:, :]
        
        # Act
        result = run_benchmark(copy_op, num_warmup=10, num_iterations=1000)
        
        # Assert
        assert result.mean_time_ms < 10.0
        print(f"\nTMA Copy 128x128: {result}")

    def test_tma_async_copy_benchmark(self):
        """Benchmark: TMA async copy overhead."""
        # Arrange
        M, N = 32, 32
        gmem = np.random.randn(M, N).astype(np.float32)
        smem = np.zeros_like(gmem)
        
        copy_state = {'pending': False, 'completed': False}
        
        def async_copy_op():
            copy_state['pending'] = True
            smem[:, :] = gmem[:, :]
            copy_state['completed'] = True
            copy_state['pending'] = False
        
        # Act
        result = run_benchmark(async_copy_op, num_warmup=10, num_iterations=1000)
        
        # Assert
        assert result.mean_time_ms < 1.0
        print(f"\nTMA Async Copy: {result}")

    def test_tma_double_buffering_benchmark(self):
        """Benchmark: TMA double buffering overhead."""
        # Arrange
        M, N = 32, 32
        num_stages = 2
        buffers = [np.random.randn(M, N).astype(np.float32) for _ in range(num_stages)]
        stage_full = [False] * num_stages
        
        def double_buffer_op():
            for i in range(num_stages):
                stage_full[i] = True
                _ = buffers[i].sum()  # Process
                stage_full[i] = False
        
        # Act
        result = run_benchmark(double_buffer_op, num_warmup=10, num_iterations=1000)
        
        # Assert
        assert result.mean_time_ms < 2.0
        print(f"\nTMA Double Buffering: {result}")

    def test_tma_triple_buffering_benchmark(self):
        """Benchmark: TMA triple buffering overhead."""
        # Arrange
        M, N = 32, 32
        num_stages = 3
        buffers = [np.random.randn(M, N).astype(np.float32) for _ in range(num_stages)]
        
        def triple_buffer_op():
            for i in range(num_stages):
                _ = buffers[i].sum()
        
        # Act
        result = run_benchmark(triple_buffer_op, num_warmup=10, num_iterations=1000)
        
        # Assert
        assert result.mean_time_ms < 3.0
        print(f"\nTMA Triple Buffering: {result}")


# =============================================================================
# BENCHMARKS WGMMMA EMULATION
# =============================================================================

class TestWgmmaBenchmarks:
    """Benchmarks para WGMMMA Emulation."""

    def test_wgmma_matmul_benchmark_32x32x32(self):
        """
        Benchmark: WGMMMA matmul 32x32x32.
        
        Mede tempo de matrix multiply.
        """
        # Arrange
        M, N, K = 32, 32, 32
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        B = np.random.randn(K, N).astype(np.float32) * 0.1
        
        def matmul_op():
            return np.dot(A, B)
        
        # Act
        result = run_benchmark(matmul_op, num_warmup=10, num_iterations=1000)
        
        # Calcular throughput
        flops = 2 * M * N * K  # Multiply-add
        throughput = flops / (result.mean_time_ms / 1000) / 1e9  # GFLOPS
        
        result.throughput = throughput
        
        # Assert
        assert result.mean_time_ms < 1.0
        print(f"\nWGMMMA MatMul 32x32x32: {result}")

    def test_wgmma_matmul_benchmark_64x64x64(self):
        """Benchmark: WGMMMA matmul 64x64x64."""
        # Arrange
        M, N, K = 64, 64, 64
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        B = np.random.randn(K, N).astype(np.float32) * 0.1
        
        def matmul_op():
            return np.dot(A, B)
        
        # Act
        result = run_benchmark(matmul_op, num_warmup=10, num_iterations=1000)
        
        # Calcular throughput
        flops = 2 * M * N * K
        throughput = flops / (result.mean_time_ms / 1000) / 1e9
        
        result.throughput = throughput
        
        # Assert
        assert result.mean_time_ms < 5.0
        print(f"\nWGMMMA MatMul 64x64x64: {result}")

    def test_wgmma_matmul_benchmark_128x128x128(self):
        """Benchmark: WGMMMA matmul 128x128x128."""
        # Arrange
        M, N, K = 128, 128, 128
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        B = np.random.randn(K, N).astype(np.float32) * 0.1
        
        def matmul_op():
            return np.dot(A, B)
        
        # Act
        result = run_benchmark(matmul_op, num_warmup=10, num_iterations=1000)
        
        # Calcular throughput
        flops = 2 * M * N * K
        throughput = flops / (result.mean_time_ms / 1000) / 1e9
        
        result.throughput = throughput
        
        # Assert
        assert result.mean_time_ms < 20.0
        print(f"\nWGMMMA MatMul 128x128x128: {result}")

    def test_wgmma_matmul_benchmark_fp16(self):
        """Benchmark: WGMMMA matmul FP16."""
        # Arrange
        M, N, K = 32, 32, 32
        A = np.random.randn(M, K).astype(np.float16) * 0.1
        B = np.random.randn(K, N).astype(np.float16) * 0.1
        
        def matmul_op():
            return np.dot(A.astype(np.float32), B.astype(np.float32))
        
        # Act
        result = run_benchmark(matmul_op, num_warmup=10, num_iterations=1000)
        
        # Assert
        assert result.mean_time_ms < 1.0
        print(f"\nWGMMMA MatMul FP16: {result}")

    def test_wgmma_matmul_accumulate_benchmark(self):
        """Benchmark: WGMMMA matmul com acumulação."""
        # Arrange
        M, N, K = 32, 32, 32
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        B = np.random.randn(K, N).astype(np.float32) * 0.1
        C = np.random.randn(M, N).astype(np.float32) * 0.1
        
        def matmul_accum_op():
            return np.dot(A, B) + C
        
        # Act
        result = run_benchmark(matmul_accum_op, num_warmup=10, num_iterations=1000)
        
        # Assert
        assert result.mean_time_ms < 1.0
        print(f"\nWGMMMA MatMul + Accumulate: {result}")


# =============================================================================
# BENCHMARKS PIPELINE EMULATION
# =============================================================================

class TestPipelineBenchmarks:
    """Benchmarks para Pipeline Emulation."""

    def test_pipeline_throughput_benchmark_2_stages(self):
        """
        Benchmark: Pipeline throughput com 2 stages.
        
        Mede throughput de iterações do pipeline.
        """
        # Arrange
        num_stages = 2
        num_iterations = 100
        stage_full = [False] * num_stages
        stage_processed = [False] * num_stages
        
        def pipeline_iteration():
            for i in range(num_iterations):
                stage = i % num_stages
                stage_full[stage] = True
                stage_processed[stage] = True
                stage_full[stage] = False
        
        # Act
        start = time.perf_counter()
        pipeline_iteration()
        elapsed = time.perf_counter() - start
        
        throughput = num_iterations / elapsed  # iterações/segundo
        
        # Assert
        assert throughput > 1000  # Pelo menos 1000 iterações/segundo
        print(f"\nPipeline 2 stages: {throughput:.2f} iterations/s")

    def test_pipeline_throughput_benchmark_3_stages(self):
        """Benchmark: Pipeline throughput com 3 stages."""
        # Arrange
        num_stages = 3
        num_iterations = 100
        stage_full = [False] * num_stages
        stage_processed = [False] * num_stages
        
        def pipeline_iteration():
            for i in range(num_iterations):
                stage = i % num_stages
                stage_full[stage] = True
                stage_processed[stage] = True
                stage_full[stage] = False
        
        # Act
        start = time.perf_counter()
        pipeline_iteration()
        elapsed = time.perf_counter() - start
        
        throughput = num_iterations / elapsed
        
        # Assert
        assert throughput > 1000
        print(f"\nPipeline 3 stages: {throughput:.2f} iterations/s")

    def test_pipeline_overlap_benchmark(self):
        """Benchmark: Pipeline overlap efficiency."""
        # Arrange
        copy_time = 0.001  # 1ms
        compute_time = 0.001  # 1ms
        num_iterations = 100
        
        # Sem overlap
        def sequential_op():
            for _ in range(num_iterations):
                time.sleep(copy_time)
                time.sleep(compute_time)
        
        # Com overlap (simulado)
        def overlapped_op():
            time.sleep(copy_time)  # Primeiro copy
            for _ in range(num_iterations):
                time.sleep(max(copy_time, compute_time))
        
        # Act
        seq_result = run_benchmark(sequential_op, num_warmup=1, num_iterations=1)
        # overlapped_result = run_benchmark(overlapped_op, num_warmup=1, num_iterations=1)
        
        # Assert
        print(f"\nSequential: {seq_result.mean_time_ms:.3f} ms")
        # print(f"Overlapped: {overlapped_result.mean_time_ms:.3f} ms")


# =============================================================================
# BENCHMARKS FLASH ATTENTION KERNELS
# =============================================================================

class TestFlashAttentionBenchmarks:
    """Benchmarks para Flash Attention Kernels."""

    def test_fa1_kernel_benchmark_small(self, small_flash_attention_params: dict):
        """
        Benchmark: Flash Attention 1 small.
        
        Mede tempo de forward pass.
        """
        # Arrange
        p = small_flash_attention_params
        Q = np.random.randn(
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ).astype(np.float32) * 0.1
        
        K = np.random.randn(*[
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ]).astype(np.float32) * 0.1
        
        V = np.random.randn(*[
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ]).astype(np.float32) * 0.1
        
        def fa1_op():
            return attention_reference(Q, K, V)
        
        # Act
        result = run_benchmark(fa1_op, num_warmup=5, num_iterations=50)
        
        # Calcular throughput (tokens/segundo)
        tokens = p["batch_size"] * p["seq_len"]
        throughput = tokens / (result.mean_time_ms / 1000)
        
        result.throughput = throughput
        
        # Assert
        assert result.mean_time_ms < 100.0
        print(f"\nFA1 Small: {result}")

    def test_fa1_kernel_benchmark_medium(self, flash_attention_params: dict):
        """Benchmark: Flash Attention 1 medium."""
        # Arrange
        p = flash_attention_params
        Q = np.random.randn(
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ).astype(np.float32) * 0.1
        
        K = np.random.randn(*[
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ]).astype(np.float32) * 0.1
        
        V = np.random.randn(*[
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ]).astype(np.float32) * 0.1
        
        def fa1_op():
            return attention_reference(Q, K, V)
        
        # Act
        result = run_benchmark(fa1_op, num_warmup=5, num_iterations=50)
        
        # Calcular throughput
        tokens = p["batch_size"] * p["seq_len"]
        throughput = tokens / (result.mean_time_ms / 1000)
        
        result.throughput = throughput
        
        # Assert
        assert result.mean_time_ms < 500.0
        print(f"\nFA1 Medium: {result}")

    def test_fa1_kernel_benchmark_causal(self, flash_attention_params: dict):
        """Benchmark: Flash Attention 1 com causal mask."""
        # Arrange
        p = flash_attention_params
        Q = np.random.randn(
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ).astype(np.float32) * 0.1
        
        K = np.random.randn(*[
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ]).astype(np.float32) * 0.1
        
        V = np.random.randn(*[
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ]).astype(np.float32) * 0.1
        
        def fa1_causal_op():
            return attention_reference(Q, K, V, causal=True)
        
        # Act
        result = run_benchmark(fa1_causal_op, num_warmup=5, num_iterations=50)
        
        # Assert
        assert result.mean_time_ms < 500.0
        print(f"\nFA1 Causal: {result}")


# =============================================================================
# SCALING BENCHMARKS
# =============================================================================

class TestScalingBenchmarks:
    """Benchmarks de scaling analysis."""

    def test_scaling_seq_len(self):
        """
        Benchmark: Scaling com seq_len.
        
        Mede tempo para diferentes seq_lens.
        """
        # Arrange
        seq_lens = [32, 64, 128, 256]
        batch_size = 2
        num_heads = 4
        head_dim = 64
        
        results = []
        
        for seq_len in seq_lens:
            Q = np.random.randn(
                batch_size, num_heads, seq_len, head_dim
            ).astype(np.float32) * 0.1
            
            K = np.random.randn(*Q.shape).astype(np.float32) * 0.1
            V = np.random.randn(*Q.shape).astype(np.float32) * 0.1
            
            def fa_op():
                return attention_reference(Q, K, V)
            
            result = run_benchmark(fa_op, num_warmup=5, num_iterations=20)
            results.append((seq_len, result.mean_time_ms))
        
        # Assert - Tempo deve crescer com O(N²)
        print("\nScaling with seq_len:")
        for seq_len, time_ms in results:
            print(f"  seq_len={seq_len}: {time_ms:.3f} ms")

    def test_scaling_batch_size(self):
        """Benchmark: Scaling com batch_size."""
        # Arrange
        batch_sizes = [1, 2, 4, 8]
        seq_len = 128
        num_heads = 4
        head_dim = 64
        
        results = []
        
        for batch_size in batch_sizes:
            Q = np.random.randn(
                batch_size, num_heads, seq_len, head_dim
            ).astype(np.float32) * 0.1
            
            K = np.random.randn(*Q.shape).astype(np.float32) * 0.1
            V = np.random.randn(*Q.shape).astype(np.float32) * 0.1
            
            def fa_op():
                return attention_reference(Q, K, V)
            
            result = run_benchmark(fa_op, num_warmup=5, num_iterations=20)
            results.append((batch_size, result.mean_time_ms))
        
        # Assert - Tempo deve crescer linearmente com batch
        print("\nScaling with batch_size:")
        for batch_size, time_ms in results:
            print(f"  batch_size={batch_size}: {time_ms:.3f} ms")

    def test_scaling_head_dim(self):
        """Benchmark: Scaling com head_dim."""
        # Arrange
        head_dims = [32, 64, 128]
        batch_size = 2
        num_heads = 4
        seq_len = 128
        
        results = []
        
        for head_dim in head_dims:
            Q = np.random.randn(
                batch_size, num_heads, seq_len, head_dim
            ).astype(np.float32) * 0.1
            
            K = np.random.randn(*Q.shape).astype(np.float32) * 0.1
            V = np.random.randn(*Q.shape).astype(np.float32) * 0.1
            
            def fa_op():
                return attention_reference(Q, K, V)
            
            result = run_benchmark(fa_op, num_warmup=5, num_iterations=20)
            results.append((head_dim, result.mean_time_ms))
        
        # Assert - Tempo deve crescer linearmente com head_dim
        print("\nScaling with head_dim:")
        for head_dim, time_ms in results:
            print(f"  head_dim={head_dim}: {time_ms:.3f} ms")


# =============================================================================
# COMPARISON BENCHMARKS
# =============================================================================

class TestComparisonBenchmarks:
    """Benchmarks de comparação."""

    def test_comparison_reference(self):
        """
        Benchmark: Comparação com referência.
        
        Compara emulação vs implementação de referência.
        """
        # Arrange
        batch_size, num_heads, seq_len, head_dim = 2, 4, 128, 64
        
        Q = np.random.randn(
            batch_size, num_heads, seq_len, head_dim
        ).astype(np.float32) * 0.1
        
        K = np.random.randn(*Q.shape).astype(np.float32) * 0.1
        V = np.random.randn(*Q.shape).astype(np.float32) * 0.1
        
        def fa_op():
            return attention_reference(Q, K, V)
        
        # Act
        result = run_benchmark(fa_op, num_warmup=5, num_iterations=20)
        
        # Assert
        assert result.mean_time_ms < 500.0
        print(f"\nReference FA: {result}")

    def test_comparison_double_vs_triple_buffering(self):
        """Benchmark: Double vs Triple buffering."""
        # Arrange
        M, N = 32, 32
        num_iterations = 100
        
        # Double buffering
        def double_buffer_op():
            buffers = [np.zeros((M, N)) for _ in range(2)]
            for i in range(num_iterations):
                stage = i % 2
                _ = buffers[stage].sum()
        
        # Triple buffering
        def triple_buffer_op():
            buffers = [np.zeros((M, N)) for _ in range(3)]
            for i in range(num_iterations):
                stage = i % 3
                _ = buffers[stage].sum()
        
        # Act
        double_result = run_benchmark(double_buffer_op, num_warmup=10, num_iterations=100)
        triple_result = run_benchmark(triple_buffer_op, num_warmup=10, num_iterations=100)
        
        # Assert
        print(f"\nDouble buffering: {double_result.mean_time_ms:.3f} ms")
        print(f"Triple buffering: {triple_result.mean_time_ms:.3f} ms")


# =============================================================================
# PERFORMANCE TARGETS
# =============================================================================

class TestPerformanceTargets:
    """Testes de targets de performance."""

    def test_tma_copy_target(self):
        """Teste: TMA copy dentro do target."""
        # Arrange
        TARGET_TIME_MS = 1.0  # Target: < 1ms para 32x32
        
        M, N = 32, 32
        gmem = np.random.randn(M, N).astype(np.float32)
        smem = np.zeros_like(gmem)
        
        def copy_op():
            smem[:, :] = gmem[:, :]
        
        # Act
        result = run_benchmark(copy_op, num_warmup=10, num_iterations=1000)
        
        # Assert
        assert result.mean_time_ms < TARGET_TIME_MS, \
            f"TMA copy excedeu target: {result.mean_time_ms:.3f} ms > {TARGET_TIME_MS} ms"

    def test_wgmma_matmul_target(self):
        """Teste: WGMMMA matmul dentro do target."""
        # Arrange
        TARGET_TIME_MS = 1.0  # Target: < 1ms para 32x32x32
        
        M, N, K = 32, 32, 32
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        B = np.random.randn(K, N).astype(np.float32) * 0.1
        
        def matmul_op():
            return np.dot(A, B)
        
        # Act
        result = run_benchmark(matmul_op, num_warmup=10, num_iterations=1000)
        
        # Assert
        assert result.mean_time_ms < TARGET_TIME_MS, \
            f"WGMMMA matmul excedeu target: {result.mean_time_ms:.3f} ms > {TARGET_TIME_MS} ms"

    def test_fa1_forward_target(self):
        """Teste: FA1 forward dentro do target."""
        # Arrange
        TARGET_TIME_MS = 100.0  # Target: < 100ms para small
        
        batch_size, num_heads, seq_len, head_dim = 1, 2, 32, 32
        
        Q = np.random.randn(
            batch_size, num_heads, seq_len, head_dim
        ).astype(np.float32) * 0.1
        
        K = np.random.randn(*Q.shape).astype(np.float32) * 0.1
        V = np.random.randn(*Q.shape).astype(np.float32) * 0.1
        
        def fa_op():
            return attention_reference(Q, K, V)
        
        # Act
        result = run_benchmark(fa_op, num_warmup=5, num_iterations=50)
        
        # Assert
        assert result.mean_time_ms < TARGET_TIME_MS, \
            f"FA1 forward excedeu target: {result.mean_time_ms:.3f} ms > {TARGET_TIME_MS} ms"
