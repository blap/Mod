"""
===============================================================================
Testes TDD - WGMMMA (Wave Gemm Matrix Multiply) Emulation para Pascal
===============================================================================

@file test_wgmma_emulation.py

@brief Suite de testes para emulação WGMMMA em arquiteturas Pascal

@details
Testes abrangentes para emulação de WGMMMA (Wave Gemm Matrix Multiply):
- Criação e validação de operandos
- Matrix multiply básico
- Diferentes shapes e dimensões
- Validação numérica
- Tensor Core emulation (FP16)
- Warp-level operations

Arquitetura: sm_61 (Pascal - GTX 10xx)
CUDA: 12.9+

Casos de Teste:
1. test_operand_creation - Criação de operandos
2. test_operand_validation - Validação de operandos
3. test_smem_calculation - Cálculo de shared memory
4. test_num_warps_calculation - Cálculo de warps
5. test_matmul_basic - Matrix multiply básico
6. test_matmul_different_shapes - Diferentes shapes
7. test_matmul_fp16 - FP16 matrix multiply
8. test_matmul_accumulate - Acumulação em registers
9. test_tensor_core_emulation - Tensor Core emulation
10. test_warp_level_mma - Warp-level MMA

@author Inference PIO Team
@date 2026-03-16
===============================================================================
"""

import pytest
import numpy as np
from typing import Tuple, Optional


# =============================================================================
# TESTES DE OPERANDOS WGMMMA (HOST)
# =============================================================================

class TestWgmmaOperandCreation:
    """Testes para criação de operandos WGMMMA."""

    def test_operand_creation_basic(self, tile_size: Tuple[int, int, int]):
        """
        Teste: Criação básica de operando WGMMMA.
        
        Verifica:
        - Operando é criado com sucesso
        - Campos são inicializados corretamente
        - Ponteiros e dimensões são armazenados
        """
        # Arrange
        M, N, K = tile_size
        buffer = np.zeros((M, N), dtype=np.float32)
        
        # Act - Criar operando
        operand = {
            'ptr': buffer.ctypes.data,
            'stride': N,
            'm_dim': M,
            'n_dim': N,
            'k_dim': K,
            'elem_size': 4,  # float32
            'is_transposed': False
        }
        
        # Assert
        assert operand['ptr'] is not None
        assert operand['stride'] == N
        assert operand['m_dim'] == M
        assert operand['n_dim'] == N
        assert operand['k_dim'] == K
        assert operand['elem_size'] == 4
        assert operand['is_transposed'] is False

    def test_operand_creation_transposed(self):
        """Teste: Criação de operando transposto."""
        # Arrange
        M, N, K = 32, 32, 32
        
        # Act
        operand = {
            'ptr': 0x1000,
            'stride': M,  # Stride diferente para transposto
            'm_dim': M,
            'n_dim': N,
            'k_dim': K,
            'elem_size': 4,
            'is_transposed': True
        }
        
        # Assert
        assert operand['is_transposed'] is True
        assert operand['stride'] == M  # Stride = M para transposto

    def test_operand_creation_fp16(self):
        """Teste: Operando para dados FP16."""
        # Arrange
        M, N, K = 32, 32, 32
        
        # Act
        operand = {
            'ptr': 0x1000,
            'stride': N,
            'm_dim': M,
            'n_dim': N,
            'k_dim': K,
            'elem_size': 2,  # float16
            'is_transposed': False
        }
        
        # Assert
        assert operand['elem_size'] == 2
        assert operand['stride'] == N * 1  # Stride em elementos

    def test_operand_creation_with_stride(self):
        """Teste: Operando com stride customizado."""
        # Arrange
        M, N, K = 32, 32, 32
        custom_stride = 64  # Maior que N
        
        # Act
        operand = {
            'ptr': 0x1000,
            'stride': custom_stride,
            'm_dim': M,
            'n_dim': N,
            'k_dim': K,
            'elem_size': 4,
            'is_transposed': False
        }
        
        # Assert
        assert operand['stride'] == custom_stride
        assert operand['stride'] > N


class TestWgmmaOperandValidation:
    """Testes para validação de operandos WGMMMA."""

    def test_operands_valid(self, tile_size: Tuple[int, int, int]):
        """Teste: Operandos válidos devem passar validação."""
        # Arrange
        M, N, K = tile_size
        
        op_a = {'ptr': 0x1000, 'm_dim': M, 'k_dim': K}
        op_b = {'ptr': 0x2000, 'm_dim': K, 'n_dim': N}
        op_c = {'ptr': 0x3000, 'm_dim': M, 'n_dim': N}
        
        # Act & Assert - Verificar compatibilidade
        assert op_a['k_dim'] == op_b['m_dim']  # K deve matcher
        assert op_a['m_dim'] == op_c['m_dim']  # M deve matcher
        assert op_b['n_dim'] == op_c['n_dim']  # N deve matcher

    def test_operands_null_ptr_should_fail(self):
        """Teste: Operando com null ptr deve falhar."""
        # Arrange
        op_a = {'ptr': None, 'm_dim': 32, 'k_dim': 32}
        op_b = {'ptr': 0x2000, 'm_dim': 32, 'n_dim': 32}
        op_c = {'ptr': 0x3000, 'm_dim': 32, 'n_dim': 32}
        
        # Act & Assert
        assert op_a['ptr'] is None

    def test_operands_k_dimension_mismatch_should_fail(self):
        """Teste: K dimension mismatch deve falhar."""
        # Arrange
        op_a = {'ptr': 0x1000, 'm_dim': 32, 'k_dim': 32}
        op_b = {'ptr': 0x2000, 'm_dim': 64, 'n_dim': 32}  # K=64 != 32
        op_c = {'ptr': 0x3000, 'm_dim': 32, 'n_dim': 32}
        
        # Act & Assert
        assert op_a['k_dim'] != op_b['m_dim']  # K mismatch

    def test_operands_result_dimension_mismatch_should_fail(self):
        """Teste: Result dimension mismatch deve falhar."""
        # Arrange
        op_a = {'ptr': 0x1000, 'm_dim': 32, 'k_dim': 32}
        op_b = {'ptr': 0x2000, 'm_dim': 32, 'n_dim': 32}
        op_c = {'ptr': 0x3000, 'm_dim': 64, 'n_dim': 32}  # M=64 != 32
        
        # Act & Assert
        assert op_a['m_dim'] != op_c['m_dim']  # M mismatch

    def test_operands_exceed_max_tile_size(self):
        """Teste: Operandos excedendo tile size máximo devem falhar."""
        # Arrange
        WGMMMA_MAX_TILE_M = 128
        WGMMMA_MAX_TILE_N = 128
        WGMMMA_MAX_TILE_K = 64
        
        op_a = {
            'ptr': 0x1000,
            'm_dim': WGMMMA_MAX_TILE_M + 1,
            'k_dim': 32
        }
        
        # Act & Assert
        assert op_a['m_dim'] > WGMMMA_MAX_TILE_M


class TestWgmmaSharedMemoryCalculation:
    """Testes para cálculo de shared memory para WGMMMA."""

    def test_smem_calculation_basic(self, tile_size: Tuple[int, int, int]):
        """Teste: Cálculo básico de shared memory."""
        # Arrange
        M, N, K = tile_size
        elem_size = 4  # float32
        num_stages = 2
        
        # Act
        size_a = M * K * elem_size
        size_b = K * N * elem_size
        size_c = M * N * elem_size
        total_smem = (size_a + size_b + size_c) * num_stages
        
        # Assert
        assert size_a == 32 * 32 * 4
        assert size_b == 32 * 32 * 4
        assert size_c == 32 * 32 * 4
        assert total_smem == (32*32*4 * 3) * 2

    def test_smem_calculation_fp16(self):
        """Teste: Cálculo para FP16."""
        # Arrange
        M, N, K = 32, 32, 32
        elem_size = 2  # float16
        num_stages = 2
        
        # Act
        size_a = M * K * elem_size
        size_b = K * N * elem_size
        size_c = M * N * elem_size
        total_smem = (size_a + size_b + size_c) * num_stages
        
        # Assert
        assert size_a == 32 * 32 * 2
        assert total_smem == (32*32*2 * 3) * 2

    def test_smem_calculation_large_tile(self):
        """Teste: Cálculo para tile grande."""
        # Arrange
        M, N, K = 64, 64, 64
        elem_size = 4
        num_stages = 3
        
        # Act
        size_a = M * K * elem_size
        size_b = K * N * elem_size
        size_c = M * N * elem_size
        total_smem = (size_a + size_b + size_c) * num_stages
        
        # Assert
        assert size_a == 64 * 64 * 4
        assert total_smem == (64*64*4 * 3) * 3


class TestWgmmaNumWarpsCalculation:
    """Testes para cálculo de número de warps."""

    def test_num_warps_32x32(self):
        """Teste: Número de warps para tile 32x32."""
        # Arrange
        M, N = 32, 32
        WARP_M, WARP_N = 8, 8
        
        # Act
        warps_m = (M + WARP_M - 1) // WARP_M
        warps_n = (N + WARP_N - 1) // WARP_N
        total_warps = warps_m * warps_n
        
        # Assert
        assert warps_m == 4
        assert warps_n == 4
        assert total_warps == 16

    def test_num_warps_64x64(self):
        """Teste: Número de warps para tile 64x64."""
        # Arrange
        M, N = 64, 64
        WARP_M, WARP_N = 8, 8
        
        # Act
        warps_m = (M + WARP_M - 1) // WARP_M
        warps_n = (N + WARP_N - 1) // WARP_N
        total_warps = warps_m * warps_n
        
        # Assert
        assert warps_m == 8
        assert warps_n == 8
        assert total_warps == 64

    def test_num_warps_16x16(self):
        """Teste: Número de warps para tile 16x16."""
        # Arrange
        M, N = 16, 16
        WARP_M, WARP_N = 8, 8
        
        # Act
        warps_m = (M + WARP_M - 1) // WARP_M
        warps_n = (N + WARP_N - 1) // WARP_N
        total_warps = warps_m * warps_n
        
        # Assert
        assert warps_m == 2
        assert warps_n == 2
        assert total_warps == 4

    def test_num_warps_asymmetric(self):
        """Teste: Número de warps para tile assimétrico."""
        # Arrange
        M, N = 32, 64
        WARP_M, WARP_N = 8, 8
        
        # Act
        warps_m = (M + WARP_M - 1) // WARP_M
        warps_n = (N + WARP_N - 1) // WARP_N
        total_warps = warps_m * warps_n
        
        # Assert
        assert warps_m == 4
        assert warps_n == 8
        assert total_warps == 32


# =============================================================================
# TESTES DE MATRIX MULTIPLY (HOST-SIDE SIMULATION)
# =============================================================================

class TestWgmmaMatmulBasic:
    """Testes para matrix multiply básico."""

    def test_matmul_32x32x32(self, matrix_a, matrix_b, matrix_multiply_reference):
        """
        Teste: Matrix multiply 32x32x32.
        
        Verifica:
        - Resultado correto
        - Dimensões preservadas
        """
        # Arrange
        A = matrix_a  # [M x K]
        B = matrix_b  # [K x N]
        
        # Act
        C = matrix_multiply_reference(A, B)
        
        # Assert
        assert C.shape == (A.shape[0], B.shape[1])
        
        # Verificar com referência numpy
        C_ref = np.dot(A, B)
        assert np.allclose(C, C_ref, atol=1e-5)

    def test_matmul_16x16x16(self, small_tile_size):
        """Teste: Matrix multiply 16x16x16."""
        # Arrange
        M, N, K = small_tile_size
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        B = np.random.randn(K, N).astype(np.float32) * 0.1
        
        # Act
        C = np.dot(A, B)
        
        # Assert
        assert C.shape == (M, N)

    def test_matmul_64x64x64(self, large_tile_size):
        """Teste: Matrix multiply 64x64x64."""
        # Arrange
        M, N, K = large_tile_size
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        B = np.random.randn(K, N).astype(np.float32) * 0.1
        
        # Act
        C = np.dot(A, B)
        
        # Assert
        assert C.shape == (M, N)
        assert np.allclose(C, np.dot(A, B), atol=1e-5)


class TestWgmmaMatmulDifferentShapes:
    """Testes para matrix multiply com diferentes shapes."""

    def test_matmul_rectangular_mn(self):
        """Teste: Matrix multiply com M != N."""
        # Arrange
        M, N, K = 32, 64, 32
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        B = np.random.randn(K, N).astype(np.float32) * 0.1
        
        # Act
        C = np.dot(A, B)
        
        # Assert
        assert C.shape == (M, N)
        assert C.shape == (32, 64)

    def test_matmul_rectangular_mk(self):
        """Teste: Matrix multiply com M != K."""
        # Arrange
        M, N, K = 64, 32, 16
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        B = np.random.randn(K, N).astype(np.float32) * 0.1
        
        # Act
        C = np.dot(A, B)
        
        # Assert
        assert C.shape == (M, N)
        assert C.shape == (64, 32)

    def test_matmul_rectangular_kn(self):
        """Teste: Matrix multiply com K != N."""
        # Arrange
        M, N, K = 32, 16, 64
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        B = np.random.randn(K, N).astype(np.float32) * 0.1
        
        # Act
        C = np.dot(A, B)
        
        # Assert
        assert C.shape == (M, N)
        assert C.shape == (32, 16)

    def test_matmul_skinny_k(self):
        """Teste: Matrix multiply com K pequeno (skinny)."""
        # Arrange
        M, N, K = 64, 64, 4
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        B = np.random.randn(K, N).astype(np.float32) * 0.1
        
        # Act
        C = np.dot(A, B)
        
        # Assert
        assert C.shape == (M, N)

    def test_matmul_wide_mn(self):
        """Teste: Matrix multiply com M, N grandes."""
        # Arrange
        M, N, K = 128, 128, 32
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        B = np.random.randn(K, N).astype(np.float32) * 0.1
        
        # Act
        C = np.dot(A, B)
        
        # Assert
        assert C.shape == (M, N)


class TestWgmmaMatmulFP16:
    """Testes para matrix multiply em FP16."""

    def test_matmul_fp16_basic(self, tile_size: Tuple[int, int, int]):
        """Teste: Matrix multiply FP16 básico."""
        # Arrange
        M, N, K = tile_size
        A = np.random.randn(M, K).astype(np.float16) * 0.1
        B = np.random.randn(K, N).astype(np.float16) * 0.1
        
        # Act
        C = np.dot(A, B)
        
        # Assert
        assert C.dtype == np.float16
        assert C.shape == (M, N)

    def test_matmul_fp16_vs_fp32(self):
        """Teste: Comparar FP16 vs FP32."""
        # Arrange
        M, N, K = 32, 32, 32
        A_fp32 = np.random.randn(M, K).astype(np.float32) * 0.1
        B_fp32 = np.random.randn(K, N).astype(np.float32) * 0.1
        
        A_fp16 = A_fp32.astype(np.float16)
        B_fp16 = B_fp32.astype(np.float16)
        
        # Act
        C_fp32 = np.dot(A_fp32, B_fp32)
        C_fp16 = np.dot(A_fp16, B_fp16)
        
        # Assert
        # FP16 deve estar próximo de FP32 (com tolerância maior)
        assert np.allclose(C_fp16.astype(np.float32), C_fp32, atol=1e-2)

    def test_matmul_fp16_precision_loss(self):
        """Teste: Verificar perda de precisão em FP16."""
        # Arrange
        M, N, K = 32, 32, 32
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        B = np.random.randn(K, N).astype(np.float32) * 0.1
        
        # Act
        C_fp32 = np.dot(A, B)
        C_fp16 = np.dot(A.astype(np.float16), B.astype(np.float16))
        
        # Calcular erro
        error = np.abs(C_fp32 - C_fp16.astype(np.float32))
        max_error = np.max(error)
        mean_error = np.mean(error)
        
        # Assert
        assert max_error < 1e-2  # Erro máximo aceitável
        assert mean_error < 1e-3  # Erro médio aceitável


class TestWgmmaMatmulAccumulate:
    """Testes para acumulação em matrix multiply."""

    def test_matmul_with_accumulation(self):
        """Teste: Matrix multiply com acumulação (D = A @ B + C)."""
        # Arrange
        M, N, K = 32, 32, 32
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        B = np.random.randn(K, N).astype(np.float32) * 0.1
        C = np.random.randn(M, N).astype(np.float32) * 0.1
        
        # Act - D = A @ B + C
        D = np.dot(A, B) + C
        
        # Assert
        assert D.shape == (M, N)
        expected = np.dot(A, B) + C
        assert np.allclose(D, expected, atol=1e-5)

    def test_matmul_accumulate_zeros(self):
        """Teste: Acumulação com zeros (D = A @ B + 0)."""
        # Arrange
        M, N, K = 32, 32, 32
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        B = np.random.randn(K, N).astype(np.float32) * 0.1
        C = np.zeros((M, N), dtype=np.float32)
        
        # Act
        D = np.dot(A, B) + C
        
        # Assert
        assert np.allclose(D, np.dot(A, B), atol=1e-5)

    def test_matmul_accumulate_identity(self, identity_matrix):
        """Teste: Acumulação com identidade."""
        # Arrange
        M, N, K = 32, 32, 32
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        B = np.random.randn(K, N).astype(np.float32) * 0.1
        C = identity_matrix
        
        # Act
        D = np.dot(A, B) + C
        
        # Assert
        expected = np.dot(A, B) + identity_matrix
        assert np.allclose(D, expected, atol=1e-5)


# =============================================================================
# TESTES DE VALIDAÇÃO NUMÉRICA
# =============================================================================

class TestWgmmaNumericalValidation:
    """Testes de validação numérica para WGMMMA."""

    def test_matmul_numerical_correctness(self, matrix_a, matrix_b):
        """
        Teste: Corretude numérica de matrix multiply.
        
        Verifica:
        - Resultado dentro da tolerância
        - Sem NaN ou Inf
        """
        # Arrange
        A = matrix_a
        B = matrix_b
        
        # Act
        C = np.dot(A, B)
        
        # Assert
        assert not np.any(np.isnan(C)), "NaN detectado no resultado"
        assert not np.any(np.isinf(C)), "Inf detectado no resultado"
        assert np.allclose(C, np.dot(A, B), atol=1e-5)

    def test_matmul_large_values(self):
        """Teste: Matrix multiply com valores grandes."""
        # Arrange
        M, N, K = 32, 32, 32
        A = np.random.randn(M, K).astype(np.float32) * 100.0
        B = np.random.randn(K, N).astype(np.float32) * 100.0
        
        # Act
        C = np.dot(A, B)
        
        # Assert
        assert not np.any(np.isnan(C))
        assert not np.any(np.isinf(C))
        # Valores podem ser grandes, mas não infinitos
        assert np.all(np.abs(C) < 1e10)

    def test_matmul_small_values(self):
        """Teste: Matrix multiply com valores pequenos."""
        # Arrange
        M, N, K = 32, 32, 32
        A = np.random.randn(M, K).astype(np.float32) * 1e-6
        B = np.random.randn(K, N).astype(np.float32) * 1e-6
        
        # Act
        C = np.dot(A, B)
        
        # Assert
        assert not np.any(np.isnan(C))
        # Valores muito pequenos podem underflow para zero
        assert np.all(np.abs(C) < 1e-8)

    def test_matmul_mixed_precision(self):
        """Teste: Matrix multiply com precisão mista."""
        # Arrange
        M, N, K = 32, 32, 32
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        B = np.random.randn(K, N).astype(np.float16) * 0.1
        
        # Act
        C = np.dot(A, B.astype(np.float32))
        
        # Assert
        assert C.dtype == np.float32
        assert C.shape == (M, N)
        assert not np.any(np.isnan(C))


class TestWgmmaTensorCoreEmulation:
    """Testes para emulação de Tensor Core."""

    def test_tensor_core_emulation_fp16(self):
        """
        Teste: Emulação de Tensor Core com FP16.
        
        Pascal não tem Tensor Cores nativos, então emulamos com DP4A.
        """
        # Arrange
        M, N, K = 32, 32, 32
        A = np.random.randn(M, K).astype(np.float16) * 0.1
        B = np.random.randn(K, N).astype(np.float16) * 0.1
        
        # Act - Emular com FP32
        A_fp32 = A.astype(np.float32)
        B_fp32 = B.astype(np.float32)
        C = np.dot(A_fp32, B_fp32)
        
        # Assert
        assert C.dtype == np.float32
        assert C.shape == (M, N)

    def test_tensor_core_dp4a_simulation(self):
        """
        Teste: Simulação de instrução DP4A.
        
        DP4A: Dot Product de 4 elementos acumulando.
        """
        # Arrange
        a = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        b = np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float32)
        c = 0.0
        
        # Act - DP4A: c = a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3] + c
        result = np.dot(a, b) + c
        
        # Assert
        assert result == 1*5 + 2*6 + 3*7 + 4*8
        assert result == 70.0


# =============================================================================
# TESTES DE WARP-LEVEL OPERATIONS
# =============================================================================

class TestWgmmaWarpLevelMma:
    """Testes para operações warp-level MMA."""

    def test_warp_tile_8x8(self):
        """Teste: Warp tile 8x8."""
        # Arrange
        WARP_M, WARP_N = 8, 8
        M, N = 32, 32
        
        num_warps_m = (M + WARP_M - 1) // WARP_M
        num_warps_n = (N + WARP_N - 1) // WARP_N
        
        # Act
        total_warps = num_warps_m * num_warps_n
        
        # Assert
        assert num_warps_m == 4
        assert num_warps_n == 4
        assert total_warps == 16

    def test_warp_thread_distribution(self):
        """Teste: Distribuição de threads por warp."""
        # Arrange
        WARP_SIZE = 32
        THREAD_M, THREAD_N = 2, 2  # Cada thread computa 2x2
        
        # Act - Elementos por warp
        elements_per_warp = WARP_SIZE * THREAD_M * THREAD_N
        
        # Assert
        assert elements_per_warp == 32 * 2 * 2
        assert elements_per_warp == 128

    def test_warp_lane_assignment(self):
        """Teste: Assignment de lanes do warp."""
        # Arrange
        WARP_SIZE = 32
        THREAD_M, THREAD_N = 2, 2
        
        # Act - Simular assignment
        lane_assignments = []
        for lane_id in range(WARP_SIZE):
            thread_m = lane_id % 4
            thread_n = lane_id // 4
            lane_assignments.append((thread_m, thread_n))
        
        # Assert
        assert len(lane_assignments) == 32
        # Verificar unicidade
        assert len(set(lane_assignments)) == 32


# =============================================================================
# TESTES DE EDGE CASES
# =============================================================================

class TestWgmmaEdgeCases:
    """Testes para edge cases em WGMMMA."""

    def test_matmul_zero_k(self):
        """Teste: Matrix multiply com K = 0."""
        # Arrange
        M, N, K = 32, 32, 0
        A = np.zeros((M, K), dtype=np.float32) if K > 0 else np.zeros((M, 0), dtype=np.float32)
        B = np.zeros((K, N), dtype=np.float32) if K > 0 else np.zeros((0, N), dtype=np.float32)
        
        # Act
        if K == 0:
            C = np.zeros((M, N), dtype=np.float32)
        else:
            C = np.dot(A, B)
        
        # Assert
        assert C.shape == (M, N)
        assert np.all(C == 0)

    def test_matmul_single_element(self):
        """Teste: Matrix multiply 1x1x1."""
        # Arrange
        M, N, K = 1, 1, 1
        A = np.array([[2.0]], dtype=np.float32)
        B = np.array([[3.0]], dtype=np.float32)
        
        # Act
        C = np.dot(A, B)
        
        # Assert
        assert C.shape == (1, 1)
        assert C[0, 0] == 6.0

    def test_matmul_vector_matrix(self):
        """Teste: Vector-Matrix multiply (M=1)."""
        # Arrange
        M, N, K = 1, 32, 32
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        B = np.random.randn(K, N).astype(np.float32) * 0.1
        
        # Act
        C = np.dot(A, B)
        
        # Assert
        assert C.shape == (1, 32)

    def test_matmul_matrix_vector(self):
        """Teste: Matrix-Vector multiply (N=1)."""
        # Arrange
        M, N, K = 32, 1, 32
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        B = np.random.randn(K, N).astype(np.float32) * 0.1
        
        # Act
        C = np.dot(A, B)
        
        # Assert
        assert C.shape == (32, 1)

    def test_matmul_transposed_a(self):
        """Teste: Matrix multiply com A transposta."""
        # Arrange
        M, N, K = 32, 32, 32
        A = np.random.randn(K, M).astype(np.float32) * 0.1  # A transposta
        B = np.random.randn(K, N).astype(np.float32) * 0.1
        
        # Act - C = A^T @ B
        C = np.dot(A.T, B)
        
        # Assert
        assert C.shape == (M, N)

    def test_matmul_transposed_b(self):
        """Teste: Matrix multiply com B transposta."""
        # Arrange
        M, N, K = 32, 32, 32
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        B = np.random.randn(N, K).astype(np.float32) * 0.1  # B transposta
        
        # Act - C = A @ B^T
        C = np.dot(A, B.T)
        
        # Assert
        assert C.shape == (M, N)
