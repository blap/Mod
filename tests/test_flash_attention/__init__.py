"""
Testes TDD para Flash Attention (FA1, FA2, FA3) e Backward Pass.

Este pacote contém uma suite completa de testes para as implementações
de Flash Attention V1, V2, V3 e seus respectivos backward passes.

Estrutura:
- conftest.py: Fixtures compartilhadas
- test_flash_attention_1.py: Testes específicos para FA1
- test_flash_attention_2.py: Testes específicos para FA2
- test_flash_attention_3.py: Testes específicos para FA3
- test_flash_attention_backward.py: Testes de backward pass
- test_flash_attention_numerical.py: Validação numérica (gradcheck)
- test_flash_attention_performance.py: Benchmarks de performance

Marks disponíveis:
- @pytest.mark.cuda: Testes que requerem CUDA
- @pytest.mark.slow: Testes lentos (benchmarks)
- @pytest.mark.numerical: Testes de validação numérica
- @pytest.mark.fa1: Testes específicos para FA1
- @pytest.mark.fa2: Testes específicos para FA2
- @pytest.mark.fa3: Testes específicos para FA3
- @pytest.mark.backward: Testes de backward pass
- @pytest.mark.gqa: Testes de GQA/MQA

Usage:
    # Rodar todos os testes
    pytest tests/test_flash_attention/

    # Rodar testes específicos
    pytest tests/test_flash_attention/test_flash_attention_1.py
    pytest tests/test_flash_attention/test_flash_attention_2.py
    pytest tests/test_flash_attention/test_flash_attention_3.py

    # Rodar com marks
    pytest -m cuda tests/test_flash_attention/
    pytest -m slow tests/test_flash_attention/
    pytest -m numerical tests/test_flash_attention/

    # Rodar com verbose
    pytest -v tests/test_flash_attention/

    # Rodar com coverage
    pytest --cov=src/inference_pio/plugins/flash_attention tests/test_flash_attention/

Autor: Inference PIO Team
Data: 2026-03-16
"""

__version__ = "1.0.0"
__author__ = "Inference PIO Team"

# Test fixtures disponíveis
from .conftest import (
    # Configuração
    cuda_available,
    compute_capability,
    recommended_fa_version,
    
    # Tensores de amostra
    sample_qkv,
    sample_qkv_large,
    sample_qkv_small,
    sample_qkv_gqa,
    
    # Parâmetros parametrizados
    batch_size,
    seq_len,
    head_dim,
    num_heads,
    causal,
    
    # Implementações de referência
    reference_attention_forward,
    reference_attention_backward,
    
    # Utilitários
    tensor_rng,
    create_tensor,
    create_qkv_pair,
    assert_finite,
    assert_close,
)

__all__ = [
    # Configuração
    "cuda_available",
    "compute_capability",
    "recommended_fa_version",
    
    # Tensores de amostra
    "sample_qkv",
    "sample_qkv_large",
    "sample_qkv_small",
    "sample_qkv_gqa",
    
    # Parâmetros parametrizados
    "batch_size",
    "seq_len",
    "head_dim",
    "num_heads",
    "causal",
    
    # Implementações de referência
    "reference_attention_forward",
    "reference_attention_backward",
    
    # Utilitários
    "tensor_rng",
    "create_tensor",
    "create_qkv_pair",
    "assert_finite",
    "assert_close",
]
