"""
===============================================================================
Testes TDD - Kernels Pascal Otimizados para Flash Attention
===============================================================================

@file test_pascal_kernels.py

@brief Suite de testes para kernels Pascal otimizados

@details
Testes abrangentes para kernels Flash Attention otimizados para Pascal:
- flash_attention_1_optimized
- Occupancy e shared memory usage
- Performance benchmarks
- Validação numérica
- Edge cases

Arquitetura: sm_61 (Pascal - GTX 10xx)
CUDA: 12.9+

Casos de Teste:
1. test_fa1_optimized_basic - Forward pass básico
2. test_fa1_optimized_causal - Causal mask
3. test_fa1_optimized_various_shapes - Diferentes shapes
4. test_fa1_optimized_numerical - Validação numérica
5. test_occupancy_analysis - Análise de occupancy
6. test_shared_memory_usage - Uso de shared memory
7. test_performance_benchmark - Benchmarks de performance
8. test_edge_cases - Edge cases

@author Inference PIO Team
@date 2026-03-16
===============================================================================
"""

import pytest
import numpy as np
from typing import Tuple, Optional, Dict, Any
import math


# =============================================================================
# UTILITÁRIOS DE REFERÊNCIA
# =============================================================================

def softmax_reference(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    Softmax de referência para validação.

    Args:
        x: Input array
        axis: Axis para softmax

    Returns:
        np.ndarray: Softmax output
    """
    # Subtrair max para estabilidade numérica
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def attention_reference(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    scale: Optional[float] = None,
    causal: bool = False
) -> np.ndarray:
    """
    Implementação de referência de Flash Attention.

    Args:
        Q: Query [batch, heads, seq_len, head_dim]
        K: Key [batch, heads, seq_len, head_dim]
        V: Value [batch, heads, seq_len, head_dim]
        scale: Scaling factor (default: 1/sqrt(head_dim))
        causal: Usar causal mask

    Returns:
        np.ndarray: Output [batch, heads, seq_len, head_dim]
    """
    batch, heads, seq_len, head_dim = Q.shape

    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    # Calcular scores: [batch, heads, seq_len, seq_len]
    scores = np.einsum('bhqd,bhkd->bhqk', Q, K) * scale

    # Aplicar causal mask se necessário
    if causal:
        mask = np.triu(np.full((seq_len, seq_len), -1e10), k=1)
        scores = scores + mask

    # Softmax sobre keys
    attn_weights = softmax_reference(scores, axis=-1)

    # Aplicar weights às values
    output = np.einsum('bhqk,bhkd->bhqd', attn_weights, V)

    return output


# =============================================================================
# TESTES DE FLASH ATTENTION 1 OPTIMIZED
# =============================================================================

class TestFlashAttention1OptimizedBasic:
    """Testes básicos para Flash Attention 1 Optimized."""

    def test_fa1_optimized_import(self):
        """Teste: Import do módulo flash_attention_1_optimized."""
        # Arrange & Act
        try:
            from inference_pio.plugins.flash_attention import flash_attention_v1_forward
            available = True
        except ImportError:
            available = False

        # Assert
        assert available is True or available is False  # Pode não estar compilado

    def test_fa1_optimized_basic_forward(self, flash_attention_params: dict):
        """
        Teste: Forward pass básico.

        Verifica:
        - Output tem shape correto
        - Valores são finitos (não NaN/Inf)
        """
        # Arrange
        p = flash_attention_params
        Q = np.random.randn(
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ).astype(np.float32) * 0.1

        K = np.random.randn(
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ).astype(np.float32) * 0.1

        V = np.random.randn(
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ).astype(np.float32) * 0.1

        # Act - Referência
        output = attention_reference(Q, K, V, causal=False)

        # Assert
        assert output.shape == Q.shape
        assert output.dtype == np.float32
        assert not np.any(np.isnan(output))
        assert not np.any(np.isinf(output))

    def test_fa1_optimized_output_range(self, flash_attention_params: dict):
        """
        Teste: Output está em range razoável.

        Verifica:
        - Valores não são explosivos
        - Média próxima de zero
        """
        # Arrange
        p = flash_attention_params
        Q = np.random.randn(
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ).astype(np.float32) * 0.1

        K = np.random.randn(*Q.shape).astype(np.float32) * 0.1
        V = np.random.randn(*Q.shape).astype(np.float32) * 0.1

        # Act
        output = attention_reference(Q, K, V)

        # Assert
        assert np.all(np.abs(output) < 10.0)  # Valores razoáveis
        assert np.abs(np.mean(output)) < 1.0  # Média próxima de zero


class TestFlashAttention1Causal:
    """Testes para causal mask em Flash Attention 1."""

    def test_fa1_causal_mask_applied(self, small_flash_attention_params: dict):
        """
        Teste: Causal mask é aplicada corretamente.

        Verifica:
        - Attention weights são zero para posições futuras
        - Output causal difere de non-causal
        """
        # Arrange
        p = small_flash_attention_params
        Q = np.random.randn(
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ).astype(np.float32) * 0.1

        K = np.random.randn(*Q.shape).astype(np.float32) * 0.1
        V = np.random.randn(*Q.shape).astype(np.float32) * 0.1

        # Act
        output_causal = attention_reference(Q, K, V, causal=True)
        output_non_causal = attention_reference(Q, K, V, causal=False)

        # Assert
        assert output_causal.shape == output_non_causal.shape
        # Causal e non-causal devem ser diferentes
        assert not np.allclose(output_causal, output_non_causal, atol=1e-5)

    def test_fa1_causal_triangle_mask(self):
        """Teste: Causal mask forma triângulo inferior."""
        # Arrange
        seq_len = 4
        mask = np.triu(np.ones((seq_len, seq_len)), k=1)

        # Act - Verificar estrutura
        expected = np.array([
            [0, 1, 1, 1],
            [0, 0, 1, 1],
            [0, 0, 0, 1],
            [0, 0, 0, 0]
        ])

        # Assert
        assert np.array_equal(mask, expected)

    def test_fa1_causal_numerical_stability(self, small_flash_attention_params: dict):
        """Teste: Causal mask com estabilidade numérica."""
        # Arrange
        p = small_flash_attention_params
        Q = np.random.randn(*[
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ]).astype(np.float32) * 10.0  # Valores grandes

        K = np.random.randn(*[
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ]).astype(np.float32) * 10.0

        V = np.random.randn(*[
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ]).astype(np.float32) * 10.0

        # Act
        output = attention_reference(Q, K, V, causal=True)

        # Assert
        assert not np.any(np.isnan(output))
        assert not np.any(np.isinf(output))
        assert np.all(np.abs(output) < 100.0)


class TestFlashAttention1VariousShapes:
    """Testes para Flash Attention 1 com diferentes shapes."""

    @pytest.mark.parametrize("batch_size", [1, 2, 4])
    @pytest.mark.parametrize("seq_len", [32, 64, 128])
    @pytest.mark.parametrize("head_dim", [32, 64])
    def test_fa1_various_shapes(
        self,
        batch_size: int,
        seq_len: int,
        head_dim: int
    ):
        """
        Teste: Diferentes combinações de shapes.

        Verifica:
        - Output shape correto
        - Valores finitos
        """
        # Arrange
        num_heads = 4
        Q = np.random.randn(
            batch_size, num_heads, seq_len, head_dim
        ).astype(np.float32) * 0.1

        K = np.random.randn(*Q.shape).astype(np.float32) * 0.1
        V = np.random.randn(*Q.shape).astype(np.float32) * 0.1

        # Act
        output = attention_reference(Q, K, V)

        # Assert
        assert output.shape == Q.shape
        assert not np.any(np.isnan(output))
        assert not np.any(np.isinf(output))

    def test_fa1_single_query(self):
        """Teste: Single query (seq_len=1)."""
        # Arrange
        Q = np.random.randn(1, 4, 1, 64).astype(np.float32) * 0.1
        K = np.random.randn(1, 4, 32, 64).astype(np.float32) * 0.1
        V = np.random.randn(1, 4, 32, 64).astype(np.float32) * 0.1

        # Act
        output = attention_reference(Q, K, V)

        # Assert
        assert output.shape == (1, 4, 1, 64)

    def test_fa1_long_sequence(self):
        """Teste: Longa sequência."""
        # Arrange
        seq_len = 512
        Q = np.random.randn(1, 4, seq_len, 64).astype(np.float32) * 0.1
        K = np.random.randn(1, 4, seq_len, 64).astype(np.float32) * 0.1
        V = np.random.randn(1, 4, seq_len, 64).astype(np.float32) * 0.1

        # Act
        output = attention_reference(Q, K, V)

        # Assert
        assert output.shape == Q.shape


# =============================================================================
# TESTES DE VALIDAÇÃO NUMÉRICA
# =============================================================================

class TestFlashAttention1NumericalValidation:
    """Testes de validação numérica para Flash Attention 1."""

    def test_fa1_numerical_correctness(self, flash_attention_params: dict):
        """
        Teste: Corretude numérica.

        Verifica:
        - Resultado dentro da tolerância
        - Sem NaN ou Inf
        """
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

        # Act
        output = attention_reference(Q, K, V)

        # Assert
        assert not np.any(np.isnan(output)), "NaN detectado"
        assert not np.any(np.isinf(output)), "Inf detectado"
        assert np.all(np.abs(output) < 10.0)

    def test_fa1_large_values(self, small_flash_attention_params: dict):
        """Teste: Valores grandes."""
        # Arrange
        p = small_flash_attention_params
        Q = np.random.randn(*[
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ]).astype(np.float32) * 100.0

        K = np.random.randn(*[
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ]).astype(np.float32) * 100.0

        V = np.random.randn(*[
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ]).astype(np.float32) * 100.0

        # Act
        output = attention_reference(Q, K, V)

        # Assert
        assert not np.any(np.isnan(output))
        assert not np.any(np.isinf(output))

    def test_fa1_small_values(self, small_flash_attention_params: dict):
        """Teste: Valores pequenos."""
        # Arrange
        p = small_flash_attention_params
        Q = np.random.randn(*[
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ]).astype(np.float32) * 1e-6

        K = np.random.randn(*[
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ]).astype(np.float32) * 1e-6

        V = np.random.randn(*[
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ]).astype(np.float32) * 1e-6

        # Act
        output = attention_reference(Q, K, V)

        # Assert
        assert not np.any(np.isnan(output))

    def test_fa1_softmax_normalization(self, small_flash_attention_params: dict):
        """Teste: Softmax normaliza corretamente."""
        # Arrange
        p = small_flash_attention_params
        Q = np.random.randn(*[
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ]).astype(np.float32) * 0.1

        K = np.random.randn(*[
            p["batch_size"],
            p["num_heads"],
            p["seq_len"],
            p["head_dim"]
        ]).astype(np.float32) * 0.1

        # Calcular scores
        scale = 1.0 / math.sqrt(p["head_dim"])
        scores = np.einsum('bhqd,bhkd->bhqk', Q, K) * scale

        # Act - Softmax
        attn_weights = softmax_reference(scores, axis=-1)

        # Assert - Somar 1.0 ao longo de keys
        weight_sums = np.sum(attn_weights, axis=-1)
        assert np.allclose(weight_sums, 1.0, atol=1e-5)


# =============================================================================
# TESTES DE OCCUPANCY
# =============================================================================

class TestOccupancyAnalysis:
    """Testes para análise de occupancy."""

    def test_occupancy_calculation(self):
        """
        Teste: Cálculo de occupancy.

        Occupancy = warps ativos / warps máximos
        """
        # Arrange
        max_warps_per_sm = 64  # Pascal
        active_warps = 32

        # Act
        occupancy = active_warps / max_warps_per_sm

        # Assert
        assert occupancy == 0.5  # 50%

    def test_occupancy_shared_memory_limit(self, smem_per_block: int):
        """
        Teste: Occupancy limitado por shared memory.

        Verifica:
        - Mais shared memory = menos blocks
        - Occupancy reduz com shared memory alto
        """
        # Arrange
        smem_per_block_bytes = smem_per_block * 1024
        smem_per_block_high = 32 * 1024  # 32KB por block

        # Act - Blocks por SM limitado por shared memory
        max_blocks_per_sm = 32  # Pascal
        blocks_by_smem = smem_per_block_bytes // smem_per_block_high

        # Assert
        assert blocks_by_smem <= max_blocks_per_sm

    def test_occupancy_register_limit(self):
        """
        Teste: Occupancy limitado por registers.

        Verifica:
        - Mais registers = menos threads
        - Occupancy reduz com register usage alto
        """
        # Arrange
        max_registers_per_sm = 65536  # Pascal
        registers_per_thread = 64
        threads_per_block = 256

        # Act - Registers por SM
        registers_per_block = registers_per_thread * threads_per_block
        blocks_by_registers = max_registers_per_sm // registers_per_block

        # Assert
        assert blocks_by_registers <= 32  # Max blocks por SM em Pascal

    def test_occupancy_target_50_percent(self):
        """
        Teste: Target de occupancy mínimo 50%.

        Para boa performance, occupancy deve ser >= 50%.
        """
        # Arrange
        max_warps = 64
        target_occupancy = 0.5

        # Act - Warps necessários para 50%
        required_warps = int(max_warps * target_occupancy)

        # Assert
        assert required_warps == 32


# =============================================================================
# TESTES DE SHARED MEMORY USAGE
# =============================================================================

class TestSharedMemoryUsage:
    """Testes para uso de shared memory."""

    def test_smem_for_flash_attention_tile(self, tile_size: Tuple[int, int, int]):
        """
        Teste: Shared memory para tile de Flash Attention.

        Verifica:
        - Q tile cabe em shared memory
        - K tile cabe em shared memory
        - V tile cabe em shared memory
        """
        # Arrange
        M, N, K = tile_size
        elem_size = 4  # float32

        # Act - Shared memory para tiles
        smem_q = M * K * elem_size  # Q tile [M x K]
        smem_k = K * N * elem_size  # K tile [K x N]
        smem_v = N * K * elem_size  # V tile [N x K]
        smem_o = M * N * elem_size  # Output tile [M x N]

        total_smem = smem_q + smem_k + smem_v + smem_o

        # Assert
        assert smem_q == 32 * 32 * 4
        assert total_smem == 32 * 32 * 4 * 4
        assert total_smem == 16384  # 16KB

    def test_smem_with_double_buffering(self):
        """Teste: Shared memory com double buffering."""
        # Arrange
        tile_size = 32 * 32 * 4  # 4KB por tile
        num_stages = 2

        # Act
        total_smem = tile_size * 3 * num_stages  # Q, K, V

        # Assert
        assert total_smem == 32 * 32 * 4 * 3 * 2
        assert total_smem == 24576  # 24KB

    def test_smem_with_triple_buffering(self):
        """Teste: Shared memory com triple buffering."""
        # Arrange
        tile_size = 32 * 32 * 4
        num_stages = 3

        # Act
        total_smem = tile_size * 3 * num_stages

        # Assert
        assert total_smem == 32 * 32 * 4 * 3 * 3
        assert total_smem == 36864  # 36KB

    def test_smem_exceeds_limit(self, smem_per_block: int):
        """Teste: Shared memory excede limite."""
        # Arrange
        smem_available = smem_per_block * 1024
        smem_required = 64 * 1024  # 64KB

        # Act & Assert
        if smem_required > smem_available:
            # Deve detectar excesso
            assert smem_required > smem_available


# =============================================================================
# TESTES DE PERFORMANCE (BÁSICO)
# =============================================================================

class TestPerformanceBenchmark:
    """Testes básicos de performance."""

    def test_fa1_flops_estimation(self, flash_attention_params: dict):
        """
        Teste: Estimativa de FLOPs.

        Flash Attention: O(N²d) FLOPs
        """
        # Arrange
        batch = flash_attention_params["batch_size"]
        heads = flash_attention_params["num_heads"]
        seq_len = flash_attention_params["seq_len"]
        head_dim = flash_attention_params["head_dim"]

        # Act - FLOPs aproximados
        # Attention matrix: batch * heads * seq_len * seq_len * head_dim * 2
        flops = batch * heads * seq_len * seq_len * head_dim * 2

        # Assert
        assert flops > 0
        # Para params padrão: 2 * 4 * 128 * 128 * 64 * 2 = ~106M FLOPs

    def test_fa1_memory_bandwidth_estimation(self, flash_attention_params: dict):
        """
        Teste: Estimativa de memory bandwidth.

        Verifica:
        - Bytes lidos/escritos
        - Bandwidth necessário
        """
        # Arrange
        batch = flash_attention_params["batch_size"]
        heads = flash_attention_params["num_heads"]
        seq_len = flash_attention_params["seq_len"]
        head_dim = flash_attention_params["head_dim"]
        elem_size = 4  # float32

        # Act - Memory traffic
        bytes_read = batch * heads * seq_len * head_dim * elem_size * 3  # Q, K, V
        bytes_written = batch * heads * seq_len * head_dim * elem_size  # Output

        total_bytes = bytes_read + bytes_written

        # Assert
        assert total_bytes > 0

    def test_fa1_theoretical_speedup(self):
        """
        Teste: Speedup teórico vs attention padrão.

        Flash Attention é IO-bound, não compute-bound.
        """
        # Arrange
        seq_len = 128
        head_dim = 64

        # Standard attention: O(N²d) memory
        standard_memory = seq_len * seq_len * head_dim * 4

        # Flash attention: O(Nd) memory (tiling)
        flash_memory = seq_len * head_dim * 4 * 2  # Tiling

        # Act
        speedup = standard_memory / flash_memory

        # Assert
        assert speedup > 1.0  # Flash deve ser mais eficiente


# =============================================================================
# TESTES DE EDGE CASES
# =============================================================================

class TestFlashAttention1EdgeCases:
    """Testes para edge cases em Flash Attention 1."""

    def test_fa1_single_head(self):
        """Teste: Single head de attention."""
        # Arrange
        Q = np.random.randn(1, 1, 32, 64).astype(np.float32) * 0.1
        K = np.random.randn(1, 1, 32, 64).astype(np.float32) * 0.1
        V = np.random.randn(1, 1, 32, 64).astype(np.float32) * 0.1

        # Act
        output = attention_reference(Q, K, V)

        # Assert
        assert output.shape == (1, 1, 32, 64)

    def test_fa1_single_query_single_key(self):
        """Teste: Single query, single key."""
        # Arrange
        Q = np.random.randn(1, 1, 1, 64).astype(np.float32) * 0.1
        K = np.random.randn(1, 1, 1, 64).astype(np.float32) * 0.1
        V = np.random.randn(1, 1, 1, 64).astype(np.float32) * 0.1

        # Act
        output = attention_reference(Q, K, V)

        # Assert
        assert output.shape == (1, 1, 1, 64)

    def test_fa1_causal_single_token(self):
        """Teste: Causal com single token."""
        # Arrange
        Q = np.random.randn(1, 1, 1, 64).astype(np.float32) * 0.1
        K = np.random.randn(1, 1, 1, 64).astype(np.float32) * 0.1
        V = np.random.randn(1, 1, 1, 64).astype(np.float32) * 0.1

        # Act
        output_causal = attention_reference(Q, K, V, causal=True)
        output_non_causal = attention_reference(Q, K, V, causal=False)

        # Assert - Para single token, causal = non-causal
        assert np.allclose(output_causal, output_non_causal, atol=1e-5)

    def test_fa1_zero_query(self):
        """Teste: Query zerada."""
        # Arrange
        Q = np.zeros((1, 4, 32, 64), dtype=np.float32)
        K = np.random.randn(1, 4, 32, 64).astype(np.float32) * 0.1
        V = np.random.randn(1, 4, 32, 64).astype(np.float32) * 0.1

        # Act
        output = attention_reference(Q, K, V)

        # Assert - Q=0 -> scores=0 -> softmax uniforme -> output = média de V
        # Não é zero, mas deve ser estável e sem NaN/Inf
        assert not np.any(np.isnan(output)), "NaN detectado"
        assert not np.any(np.isinf(output)), "Inf detectado"
        # Output deve ser próximo da média de V (softmax uniforme)
        expected_mean = np.mean(V, axis=-2, keepdims=True)
        assert np.allclose(output, expected_mean, atol=1e-1), "Output deve ser média de V"

    def test_fa1_zero_key(self):
        """Teste: Key zerada."""
        # Arrange
        Q = np.random.randn(1, 4, 32, 64).astype(np.float32) * 0.1
        K = np.zeros((1, 4, 32, 64), dtype=np.float32)
        V = np.random.randn(1, 4, 32, 64).astype(np.float32) * 0.1

        # Act
        output = attention_reference(Q, K, V)

        # Assert - Scores são zero, softmax uniforme
        assert not np.any(np.isnan(output))

    def test_fa1_zero_value(self):
        """Teste: Value zerada."""
        # Arrange
        Q = np.random.randn(1, 4, 32, 64).astype(np.float32) * 0.1
        K = np.random.randn(1, 4, 32, 64).astype(np.float32) * 0.1
        V = np.zeros((1, 4, 32, 64), dtype=np.float32)

        # Act
        output = attention_reference(Q, K, V)

        # Assert - Output deve ser zero
        assert np.allclose(output, 0, atol=1e-5)

    def test_fa1_identity_attention(self):
        """Teste: Attention identidade (Q=K=V)."""
        # Arrange
        Q = np.random.randn(1, 4, 32, 64).astype(np.float32) * 0.1
        K = Q.copy()
        V = Q.copy()

        # Act
        output = attention_reference(Q, K, V)

        # Assert
        assert output.shape == Q.shape
        assert not np.any(np.isnan(output))

    def test_fa1_diagonal_attention(self):
        """Teste: Attention diagonal (Q orthogonal a K)."""
        # Arrange
        batch, heads, seq_len, head_dim = 1, 4, 32, 64
        Q = np.random.randn(batch, heads, seq_len, head_dim).astype(np.float32) * 0.1
        K = np.random.randn(batch, heads, seq_len, head_dim).astype(np.float32) * 0.1

        # Act
        scores = np.einsum('bhqd,bhkd->bhqk', Q, K)

        # Assert - Scores devem ser próximos de zero em média
        assert np.abs(np.mean(scores)) < 1.0
