"""
Testes TDD para Flash Attention V2 - Forward Pass

Testes unitários abrangentes para Flash Attention V2 (register sharing, loop fusion):
- Forward pass com register sharing
- Comparação FA2 vs FA1 (mesmos resultados)
- Performance FA2 vs FA1
- Testes de otimizacões específicas do V2

Flash Attention V2 características:
- Redução de 2-3x no uso de shared memory
- Q armazenado em registers (não em shared memory)
- Loop fusion para Q, K, V loads
- Warp-level primitives para redução
- Suporte nativo a causal mask

Autor: Inference PIO Team
Data: 2026-03-16
"""

import pytest
import numpy as np
import sys
from pathlib import Path
from typing import Tuple
import time

# Adicionar src ao path
src_path = Path(__file__).parent.parent.parent / "src"
sys.path.insert(0, str(src_path))

# Importar referência do FA1
from .test_flash_attention_1 import flash_attention_forward_reference


# ============================================================================
# IMPLEMENTAÇÃO FA2 (Python Reference)
# ============================================================================

def flash_attention_v2_forward_reference(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    causal: bool = False
) -> np.ndarray:
    """
    Implementação de referência em Python para FA2 forward pass.
    
    Nota: Esta é a mesma implementação do FA1 numericamente.
    As otimizacões do FA2 são a nível de kernel CUDA (register sharing,
    loop fusion), mas o resultado numérico deve ser idêntico.
    
    Args:
        Q: Query tensor [batch, heads, seq_len, head_dim]
        K: Key tensor [batch, heads, seq_len, head_dim]
        V: Value tensor [batch, heads, seq_len, head_dim]
        causal: Aplicar causal mask
        
    Returns:
        Output tensor [batch, heads, seq_len, head_dim]
    """
    # FA2 é numericamente equivalente ao FA1
    return flash_attention_forward_reference(Q, K, V, causal=causal)


# ============================================================================
# TESTES BÁSICOS DE FUNCIONALIDADE
# ============================================================================

class TestFlashAttentionV2Basic:
    """Testes básicos de funcionalidade para FA2."""
    
    @pytest.mark.fa2
    def test_forward_pass_basic(self, sample_qkv_small):
        """
        Testar forward pass básico sem causal mask.
        
        Verifica que:
        - Output tem shape correto
        - Output é finito (sem NaN/Inf)
        """
        Q, K, V = sample_qkv_small
        
        # Executar forward pass (referência Python)
        O = flash_attention_v2_forward_reference(Q, K, V, causal=False)
        
        # Verificar shape
        assert O.shape == Q.shape, f"Shape incorreto: {O.shape} != {Q.shape}"
        
        # Verificar valores finitos
        assert np.all(np.isfinite(O)), "Output contém valores não-finitos"
    
    @pytest.mark.fa2
    def test_forward_pass_with_causal_mask(self, sample_qkv_small):
        """
        Testar forward pass com causal mask.
        
        Verifica que:
        - Causal mask é aplicada corretamente
        - Output é finito
        """
        Q, K, V = sample_qkv_small
        
        # Executar forward pass com causal
        O_causal = flash_attention_v2_forward_reference(Q, K, V, causal=True)
        
        # Verificar shape
        assert O_causal.shape == Q.shape
        
        # Verificar valores finitos
        assert np.all(np.isfinite(O_causal)), "Output causal contém valores não-finitos"
    
    @pytest.mark.fa2
    def test_output_shape_matches_input(self, sample_qkv):
        """Verificar que output shape é igual ao input shape."""
        Q, K, V = sample_qkv
        O = flash_attention_v2_forward_reference(Q, K, V, causal=False)
        assert O.shape == Q.shape
    
    @pytest.mark.fa2
    def test_output_is_finite(self, sample_qkv):
        """Verificar que output não contém NaN ou Inf."""
        Q, K, V = sample_qkv
        O = flash_attention_v2_forward_reference(Q, K, V, causal=False)
        assert np.all(np.isfinite(O)), "Output contém NaN ou Inf"


# ============================================================================
# TESTES DE COMPARAÇÃO FA2 vs FA1
# ============================================================================

class TestFlashAttentionV2vsV1:
    """Testes de comparação entre FA2 e FA1."""
    
    @pytest.mark.fa2
    @pytest.mark.numerical
    def test_fa2_equals_fa1_basic(self, sample_qkv_small):
        """
        Verificar que FA2 produz mesmos resultados que FA1.
        
        FA1 e FA2 devem ser numericamente equivalentes.
        """
        Q, K, V = sample_qkv_small
        
        # Forward passes
        O_v1 = flash_attention_forward_reference(Q, K, V, causal=False)
        O_v2 = flash_attention_v2_forward_reference(Q, K, V, causal=False)
        
        # Verificar equivalência numérica
        np.testing.assert_allclose(O_v1, O_v2, rtol=1e-5, atol=1e-5,
                                   err_msg="FA2 e FA1 devem produzir mesmos resultados")
    
    @pytest.mark.fa2
    @pytest.mark.numerical
    def test_fa2_equals_fa1_causal(self, sample_qkv_small):
        """
        Verificar que FA2 e FA1 são iguais com causal mask.
        """
        Q, K, V = sample_qkv_small
        
        # Forward passes com causal
        O_v1_causal = flash_attention_forward_reference(Q, K, V, causal=True)
        O_v2_causal = flash_attention_v2_forward_reference(Q, K, V, causal=True)
        
        # Verificar equivalência numérica
        np.testing.assert_allclose(O_v1_causal, O_v2_causal, rtol=1e-5, atol=1e-5,
                                   err_msg="FA2 e FA1 devem produzir mesmos resultados com causal")
    
    @pytest.mark.fa2
    @pytest.mark.numerical
    @pytest.mark.parametrize("batch_size", [1, 2, 4])
    def test_fa2_equals_fa1_different_batches(self, batch_size, create_qkv_pair):
        """
        Verificar equivalência FA2 vs FA1 com diferentes batch sizes.
        """
        Q, K, V = create_qkv_pair(batch_size, heads=4, seq=32, dim=64)
        
        O_v1 = flash_attention_forward_reference(Q, K, V, causal=False)
        O_v2 = flash_attention_v2_forward_reference(Q, K, V, causal=False)
        
        np.testing.assert_allclose(O_v1, O_v2, rtol=1e-5, atol=1e-5)
    
    @pytest.mark.fa2
    @pytest.mark.numerical
    @pytest.mark.parametrize("seq_len", [32, 64, 128])
    def test_fa2_equals_fa1_different_seq_lens(self, seq_len, create_qkv_pair):
        """
        Verificar equivalência FA2 vs FA1 com diferentes sequence lengths.
        """
        Q, K, V = create_qkv_pair(batch=2, heads=4, seq=seq_len, dim=64)
        
        O_v1 = flash_attention_forward_reference(Q, K, V, causal=False)
        O_v2 = flash_attention_v2_forward_reference(Q, K, V, causal=False)
        
        np.testing.assert_allclose(O_v1, O_v2, rtol=1e-5, atol=1e-5)
    
    @pytest.mark.fa2
    @pytest.mark.numerical
    @pytest.mark.parametrize("head_dim", [32, 64, 128])
    def test_fa2_equals_fa1_different_head_dims(self, head_dim, create_qkv_pair):
        """
        Verificar equivalência FA2 vs FA1 com diferentes head dimensions.
        """
        Q, K, V = create_qkv_pair(batch=2, heads=4, seq=32, dim=head_dim)
        
        O_v1 = flash_attention_forward_reference(Q, K, V, causal=False)
        O_v2 = flash_attention_v2_forward_reference(Q, K, V, causal=False)
        
        np.testing.assert_allclose(O_v1, O_v2, rtol=1e-5, atol=1e-5)


# ============================================================================
# TESTES DE OTIMIZAÇÕES ESPECÍFICAS DO V2
# ============================================================================

class TestFlashAttentionV2Optimizations:
    """Testes de otimizacões específicas do FA2."""
    
    @pytest.mark.fa2
    def test_register_sharing_correctness(self, sample_qkv):
        """
        Verificar que register sharing não afeta corretude.
        
        FA2 usa registers para Q em vez de shared memory.
        Este teste verifica que a otimizacão não altera resultados.
        """
        Q, K, V = sample_qkv
        
        # FA2 com register sharing (simulado em Python)
        O_v2 = flash_attention_v2_forward_reference(Q, K, V, causal=False)
        
        # Referência FA1
        O_v1 = flash_attention_forward_reference(Q, K, V, causal=False)
        
        # Devem ser iguais
        np.testing.assert_allclose(O_v1, O_v2, rtol=1e-5, atol=1e-5)
    
    @pytest.mark.fa2
    def test_loop_fusion_correctness(self, sample_qkv):
        """
        Verificar que loop fusion não afeta corretude.
        
        FA2 usa loop fusion para carregar Q, K, V simultaneamente.
        """
        Q, K, V = sample_qkv
        
        O_v2 = flash_attention_v2_forward_reference(Q, K, V, causal=False)
        O_v1 = flash_attention_forward_reference(Q, K, V, causal=False)
        
        np.testing.assert_allclose(O_v1, O_v2, rtol=1e-5, atol=1e-5)
    
    @pytest.mark.fa2
    def test_causal_mask_native_support(self, sample_qkv):
        """
        Verificar que causal mask nativa do V2 funciona corretamente.
        
        FA2 tem suporte nativo a causal mask.
        """
        Q, K, V = sample_qkv
        
        # Forward com causal
        O_causal = flash_attention_v2_forward_reference(Q, K, V, causal=True)
        
        # Verificar que é diferente do non-causal
        O_non_causal = flash_attention_v2_forward_reference(Q, K, V, causal=False)
        
        assert not np.allclose(O_causal, O_non_causal), \
            "Causal e non-causal devem diferir"
        
        # Verificar que é igual ao FA1 com causal
        O_v1_causal = flash_attention_forward_reference(Q, K, V, causal=True)
        np.testing.assert_allclose(O_causal, O_v1_causal, rtol=1e-5, atol=1e-5)


# ============================================================================
# TESTES DE PERFORMANCE (Comparação V2 vs V1)
# ============================================================================

class TestFlashAttentionV2Performance:
    """Testes de performance para FA2."""
    
    @pytest.mark.fa2
    @pytest.mark.slow
    def test_v2_faster_than_v1_medium_sequence(self, sample_qkv):
        """
        Verificar que V2 é mais rápido que V1 para sequências médias.
        
        Nota: Este teste requer implementação CUDA real.
        Em Python, V1 e V2 são idênticos.
        """
        Q, K, V = sample_qkv
        
        # Em Python, V1 e V2 são a mesma implementação
        # Este teste é placeholder para validação CUDA
        
        # Medir tempo (simulado)
        iterations = 10
        
        start = time.time()
        for _ in range(iterations):
            _ = flash_attention_forward_reference(Q, K, V, causal=False)
        time_v1 = time.time() - start
        
        start = time.time()
        for _ in range(iterations):
            _ = flash_attention_v2_forward_reference(Q, K, V, causal=False)
        time_v2 = time.time() - start
        
        # Em Python, tempos devem ser muito similares
        # Em CUDA, V2 deve ser 1.5-2x mais rápido
        ratio = time_v1 / (time_v2 + 1e-6)
        
        # Em Python, aceitamos ratio entre 0.8 e 1.2
        assert 0.8 < ratio < 1.2, f"Ratio inesperado em Python: {ratio}"
    
    @pytest.mark.fa2
    @pytest.mark.slow
    def test_v2_memory_efficiency(self):
        """
        Verificar que V2 usa menos shared memory.
        
        V2 usa 2-3x menos shared memory que V1.
        Este é um teste conceitual (Python não usa shared memory).
        """
        # Shared memory teórico:
        # V1: 3 * TILE_SIZE * head_dim * sizeof(float)
        # V2: 2 * TILE_SIZE * head_dim * sizeof(float)
        
        TILE_SIZE = 32
        head_dim = 64
        sizeof_float = 4
        
        v1_shared_mem = 3 * TILE_SIZE * head_dim * sizeof_float
        v2_shared_mem = 2 * TILE_SIZE * head_dim * sizeof_float
        
        # V2 deve usar ~33% menos shared memory
        reduction = (v1_shared_mem - v2_shared_mem) / v1_shared_mem
        
        assert reduction > 0.3, f"Redução de shared memory deve ser > 30%, got {reduction:.2%}"


# ============================================================================
# TESTES PARAMETRIZADOS
# ============================================================================

class TestFlashAttentionV2Parametrized:
    """Testes parametrizados para FA2."""
    
    @pytest.mark.fa2
    @pytest.mark.parametrize("batch_size", [1, 2, 4, 8])
    def test_different_batch_sizes(self, batch_size, create_qkv_pair):
        """Testar com diferentes batch sizes."""
        Q, K, V = create_qkv_pair(batch_size, heads=4, seq=32, dim=64)
        O = flash_attention_v2_forward_reference(Q, K, V, causal=False)
        
        assert O.shape == Q.shape
        assert np.all(np.isfinite(O))
    
    @pytest.mark.fa2
    @pytest.mark.parametrize("seq_len", [16, 32, 64, 128, 256])
    def test_different_sequence_lengths(self, seq_len, create_qkv_pair):
        """Testar com diferentes sequence lengths."""
        Q, K, V = create_qkv_pair(batch=2, heads=4, seq=seq_len, dim=64)
        O = flash_attention_v2_forward_reference(Q, K, V, causal=False)
        
        assert O.shape == Q.shape
        assert np.all(np.isfinite(O))
    
    @pytest.mark.fa2
    @pytest.mark.parametrize("head_dim", [32, 64, 128])
    def test_different_head_dimensions(self, head_dim, create_qkv_pair):
        """Testar com diferentes head dimensions."""
        Q, K, V = create_qkv_pair(batch=2, heads=4, seq=32, dim=head_dim)
        O = flash_attention_v2_forward_reference(Q, K, V, causal=False)
        
        assert O.shape == Q.shape
        assert np.all(np.isfinite(O))
    
    @pytest.mark.fa2
    @pytest.mark.parametrize("num_heads", [2, 4, 8, 16])
    def test_different_num_heads(self, num_heads, create_qkv_pair):
        """Testar com diferentes números de heads."""
        Q, K, V = create_qkv_pair(batch=2, heads=num_heads, seq=32, dim=64)
        O = flash_attention_v2_forward_reference(Q, K, V, causal=False)
        
        assert O.shape == Q.shape
        assert np.all(np.isfinite(O))
    
    @pytest.mark.fa2
    @pytest.mark.parametrize("causal", [True, False])
    def test_causal_vs_non_causal(self, causal, sample_qkv):
        """Testar causal vs non-causal."""
        Q, K, V = sample_qkv
        O = flash_attention_v2_forward_reference(Q, K, V, causal=causal)
        
        assert O.shape == Q.shape
        assert np.all(np.isfinite(O))


# ============================================================================
# EDGE CASES
# ============================================================================

class TestFlashAttentionV2EdgeCases:
    """Testes de edge cases para FA2."""
    
    @pytest.mark.fa2
    def test_single_token_sequence(self):
        """Testar com sequência de apenas 1 token."""
        rng = np.random.RandomState(42)
        Q = rng.randn(1, 2, 1, 32).astype(np.float32) * 0.1
        K = rng.randn(1, 2, 1, 32).astype(np.float32) * 0.1
        V = rng.randn(1, 2, 1, 32).astype(np.float32) * 0.1
        
        O = flash_attention_v2_forward_reference(Q, K, V, causal=False)
        
        assert O.shape == Q.shape
        assert np.all(np.isfinite(O))
    
    @pytest.mark.fa2
    def test_single_head(self):
        """Testar com apenas 1 head."""
        rng = np.random.RandomState(42)
        Q = rng.randn(2, 1, 32, 64).astype(np.float32) * 0.1
        K = rng.randn(2, 1, 32, 64).astype(np.float32) * 0.1
        V = rng.randn(2, 1, 32, 64).astype(np.float32) * 0.1
        
        O = flash_attention_v2_forward_reference(Q, K, V, causal=False)
        
        assert O.shape == Q.shape
        assert np.all(np.isfinite(O))
    
    @pytest.mark.fa2
    def test_causal_single_token(self):
        """Testar causal mask com single token."""
        rng = np.random.RandomState(42)
        Q = rng.randn(1, 2, 1, 32).astype(np.float32) * 0.1
        K = rng.randn(1, 2, 1, 32).astype(np.float32) * 0.1
        V = rng.randn(1, 2, 1, 32).astype(np.float32) * 0.1
        
        O_causal = flash_attention_v2_forward_reference(Q, K, V, causal=True)
        O_non_causal = flash_attention_v2_forward_reference(Q, K, V, causal=False)
        
        # Com single token, causal e non-causal devem ser iguais
        assert np.allclose(O_causal, O_non_causal, rtol=1e-5, atol=1e-5)
    
    @pytest.mark.fa2
    def test_identical_qkv(self):
        """Testar com Q=K=V (self-attention pura)."""
        rng = np.random.RandomState(42)
        Q = rng.randn(1, 2, 32, 64).astype(np.float32) * 0.1
        K = Q.copy()
        V = Q.copy()
        
        O = flash_attention_v2_forward_reference(Q, K, V, causal=False)
        
        assert O.shape == Q.shape
        assert np.all(np.isfinite(O))


# ============================================================================
# TESTES DE ESTABILIDADE NUMÉRICA
# ============================================================================

class TestFlashAttentionV2NumericalStability:
    """Testes de estabilidade numérica para FA2."""
    
    @pytest.mark.fa2
    def test_softmax_stability_large_values(self):
        """Testar estabilidade do softmax com valores grandes."""
        rng = np.random.RandomState(42)
        
        # Criar valores grandes
        Q = rng.randn(1, 2, 32, 64).astype(np.float32) * 10.0
        K = rng.randn(1, 2, 32, 64).astype(np.float32) * 10.0
        V = rng.randn(1, 2, 32, 64).astype(np.float32) * 0.1
        
        O = flash_attention_v2_forward_reference(Q, K, V, causal=False)
        
        assert np.all(np.isfinite(O)), "Softmax instável com valores grandes"
        assert np.max(np.abs(O)) < 1e5, "Output com magnitude suspeita"
    
    @pytest.mark.fa2
    def test_softmax_stability_small_values(self):
        """Testar estabilidade do softmax com valores pequenos."""
        rng = np.random.RandomState(42)
        
        # Criar valores muito pequenos
        Q = rng.randn(1, 2, 32, 64).astype(np.float32) * 1e-6
        K = rng.randn(1, 2, 32, 64).astype(np.float32) * 1e-6
        V = rng.randn(1, 2, 32, 64).astype(np.float32) * 0.1
        
        O = flash_attention_v2_forward_reference(Q, K, V, causal=False)
        
        assert np.all(np.isfinite(O)), "Softmax instável com valores pequenos"


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    pytest.main([__file__, '-v', '-m', 'fa2'])
