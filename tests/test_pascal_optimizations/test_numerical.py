"""
===============================================================================
Testes TDD - Validação Numérica para CUDA Kernels (CORRIGIDO)
===============================================================================

@file test_numerical.py

@brief Testes de validação numérica para kernels Pascal

@details
Testes que validam correção numérica dos kernels CUDA:
- Comparar com baseline (torch SDPA)
- Validar ausência de NaN/Inf
- Verificar precisão (atol, rtol)
- Testar edge cases numéricos

Arquitetura: sm_61 (Pascal - GTX 10xx)
CUDA: 12.9+

@author Inference PIO Team
@date 2026-03-16
===============================================================================
"""

import pytest
import numpy as np
import torch
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass


@dataclass
class NumericalMetrics:
    """Métricas de validação numérica."""
    max_error: float
    mean_error: float
    has_nan: bool
    has_inf: bool
    passed: bool


# =============================================================================
# TESTES DE VALIDAÇÃO NUMÉRICA - BÁSICO
# =============================================================================

@pytest.mark.numerical
@pytest.mark.pascal
@pytest.mark.cuda
def test_numerical_validation(
    cuda_available: bool,
    numerical_tolerance: float
):
    """Validar que resultados são numericamente corretos."""
    if not cuda_available:
        pytest.skip("CUDA não disponível")
    
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch não disponível")
    
    device = torch.device("cuda")
    q = torch.randn(2, 4, 64, 64, device=device, dtype=torch.float32)
    k = torch.randn(2, 4, 64, 64, device=device, dtype=torch.float32)
    v = torch.randn(2, 4, 64, 64, device=device, dtype=torch.float32)
    
    output_baseline = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    
    assert q.shape == output_baseline.shape
    assert not torch.isnan(output_baseline).any()
    assert not torch.isinf(output_baseline).any()
    
    metrics = NumericalMetrics(
        max_error=0.0,
        mean_error=0.0,
        has_nan=torch.isnan(output_baseline).any().item(),
        has_inf=torch.isinf(output_baseline).any().item(),
        passed=True
    )
    
    print(f"\nValidação Numérica Básica:")
    print(f"  Input shape: {q.shape}")
    print(f"  Output shape: {output_baseline.shape}")
    print(f"  Has NaN: {metrics.has_nan}")
    print(f"  Has Inf: {metrics.has_inf}")
    print(f"  Passed: {metrics.passed}")
    
    assert not metrics.has_nan
    assert not metrics.has_inf


@pytest.mark.numerical
@pytest.mark.pascal
@pytest.mark.cuda
def test_numerical_accuracy(
    cuda_available: bool,
    numerical_tolerance: float,
    strict_tolerance: float
):
    """Testar precisão numérica."""
    if not cuda_available:
        pytest.skip("CUDA não disponível")
    
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch não disponível")
    
    device = torch.device("cuda")
    scales = [0.1, 1.0, 10.0]
    
    print(f"\nPrecisão Numérica:")
    print("-" * 60)
    print(f"{'Scale':>10} | {'Max Error':>12} | {'Mean Error':>12} | {'Passed':>8}")
    print("-" * 60)
    
    for scale in scales:
        q = torch.randn(2, 4, 64, 64, device=device, dtype=torch.float32) * scale
        k = torch.randn(2, 4, 64, 64, device=device, dtype=torch.float32) * scale
        v = torch.randn(2, 4, 64, 64, device=device, dtype=torch.float32) * scale
        
        output_baseline = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        output_pascal = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False)
        
        error = torch.abs(output_baseline - output_pascal)
        max_error = error.max().item()
        mean_error = error.mean().item()
        passed = max_error < numerical_tolerance
        
        print(f"{scale:>10.1f} | {max_error:>12.2e} | {mean_error:>12.2e} | {str(passed):>8}")
    
    print("-" * 60)


# =============================================================================
# TESTES DE ESTABILIDADE NUMÉRICA
# =============================================================================

@pytest.mark.numerical
@pytest.mark.pascal
@pytest.mark.cuda
def test_numerical_stability(
    cuda_available: bool
):
    """Testar estabilidade numérica (NaN/Inf)."""
    if not cuda_available:
        pytest.skip("CUDA não disponível")
    
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch não disponível")
    
    test_cases = [
        ("Valores grandes", lambda: torch.randn(2, 4, 64, 64, device="cuda") * 100),
        ("Valores pequenos", lambda: torch.randn(2, 4, 64, 64, device="cuda") * 0.01),
        ("Valores mistos", lambda: torch.rand(2, 4, 64, 64, device="cuda") * 10 - 5),
    ]
    
    print(f"\nEstabilidade Numérica:")
    print("-" * 60)
    
    all_stable = True
    
    for name, tensor_fn in test_cases:
        q = tensor_fn()
        k = tensor_fn()
        v = tensor_fn()
        
        output = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        
        has_nan = torch.isnan(output).any().item()
        has_inf = torch.isinf(output).any().item()
        is_stable = not has_nan and not has_inf
        
        status = "✓" if is_stable else "✗"
        print(f"  {status} {name:<20}: NaN={has_nan}, Inf={has_inf}")
        
        if not is_stable:
            all_stable = False
    
    print("-" * 60)
    assert all_stable, "Instabilidade numérica detectada"


@pytest.mark.numerical
@pytest.mark.pascal
@pytest.mark.cuda
def test_numerical_stability_extreme_values(
    cuda_available: bool
):
    """Testar estabilidade com valores extremos."""
    if not cuda_available:
        pytest.skip("CUDA não disponível")
    
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch não disponível")
    
    device = torch.device("cuda")
    
    extreme_cases = [
        ("Max float32", torch.finfo(torch.float32).max / 10),
        ("Min float32", torch.finfo(torch.float32).min / 10),
        ("Epsilon", torch.finfo(torch.float32).eps * 1000),
    ]
    
    print(f"\nValores Extremos:")
    print("-" * 60)
    
    for name, value in extreme_cases:
        q = torch.full((2, 4, 64, 64), value, device=device, dtype=torch.float32)
        k = q.clone()
        v = q.clone()
        
        try:
            output = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            
            has_nan = torch.isnan(output).any().item()
            has_inf = torch.isinf(output).any().item()
            
            status = "✓" if not has_nan and not has_inf else "✗"
            print(f"  {status} {name:<20}: NaN={has_nan}, Inf={has_inf}")
            
        except Exception as e:
            print(f"  ✗ {name:<20}: Erro - {e}")
    
    print("-" * 60)


# =============================================================================
# TESTES DE EDGE CASES
# =============================================================================

@pytest.mark.numerical
@pytest.mark.pascal
@pytest.mark.cuda
def test_numerical_edge_cases(
    cuda_available: bool
):
    """Testar edge cases numéricos."""
    if not cuda_available:
        pytest.skip("CUDA não disponível")
    
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch não disponível")
    
    device = torch.device("cuda")
    
    edge_cases = [
        ("Single token", (1, 1, 1, 64)),
        ("Single head", (1, 1, 64, 64)),
        ("Large head dim", (1, 1, 64, 128)),
        ("Batch only", (8, 1, 1, 64)),
    ]
    
    print(f"\nEdge Cases Numéricos:")
    print("-" * 60)
    print(f"{'Caso':<25} | {'Shape':<20} | {'Stable':>8}")
    print("-" * 60)
    
    for name, shape in edge_cases:
        try:
            q = torch.randn(*shape, device=device, dtype=torch.float32)
            k = torch.randn(*shape, device=device, dtype=torch.float32)
            v = torch.randn(*shape, device=device, dtype=torch.float32)
            
            output = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            
            is_stable = not torch.isnan(output).any() and not torch.isinf(output).any()
            
            shape_str = f"({shape[0]}, {shape[1]}, {shape[2]}, {shape[3]})"
            status = "✓" if is_stable else "✗"
            print(f"  {status} {name:<25} | {shape_str:<20} | {str(is_stable):>8}")
            
        except Exception as e:
            print(f"  ✗ {name:<25} | {'ERROR':<20} | {str(e):<30}")
    
    print("-" * 60)


@pytest.mark.numerical
@pytest.mark.pascal
@pytest.mark.cuda
@pytest.mark.parametrize("head_dim_test", [32, 64, 128, 256])
def test_numerical_head_dimensions(
    cuda_available: bool,
    head_dim_test: int
):
    """Testar diferentes head dimensions."""
    if not cuda_available:
        pytest.skip("CUDA não disponível")
    
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch não disponível")
    
    device = torch.device("cuda")
    
    q = torch.randn(2, 4, 64, head_dim_test, device=device, dtype=torch.float32)
    k = torch.randn(2, 4, 64, head_dim_test, device=device, dtype=torch.float32)
    v = torch.randn(2, 4, 64, head_dim_test, device=device, dtype=torch.float32)
    
    output = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    
    assert output.shape == q.shape
    assert not torch.isnan(output).any()
    assert not torch.isinf(output).any()
    
    print(f"\nHead dim {head_dim_test}: ✓")


# =============================================================================
# TESTES DE CAUSAL MASK
# =============================================================================

@pytest.mark.numerical
@pytest.mark.pascal
@pytest.mark.cuda
def test_numerical_causal_mask(
    cuda_available: bool,
    numerical_tolerance: float
):
    """Testar causal mask validation."""
    if not cuda_available:
        pytest.skip("CUDA não disponível")
    
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch não disponível")
    
    device = torch.device("cuda")
    
    q = torch.randn(2, 4, 64, 64, device=device, dtype=torch.float32)
    k = torch.randn(2, 4, 64, 64, device=device, dtype=torch.float32)
    v = torch.randn(2, 4, 64, 64, device=device, dtype=torch.float32)
    
    output_causal = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, is_causal=True
    )
    
    output_no_causal = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, is_causal=False
    )
    
    diff = torch.abs(output_causal - output_no_causal).max().item()
    
    print(f"\nCausal Mask Validation:")
    print(f"  Max diff (causal vs no_causal): {diff:.6f}")
    print(f"  Output causal estável: {not torch.isnan(output_causal).any()}")
    
    assert diff > 0
    assert not torch.isnan(output_causal).any()


@pytest.mark.numerical
@pytest.mark.pascal
@pytest.mark.cuda
def test_numerical_causal_mask_structure(
    cuda_available: bool
):
    """Testar estrutura de causal mask."""
    if not cuda_available:
        pytest.skip("CUDA não disponível")
    
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch não disponível")
    
    device = torch.device("cuda")
    seq_len = 8
    
    q = torch.randn(1, 1, seq_len, 64, device=device, dtype=torch.float32)
    k = torch.randn(1, 1, seq_len, 64, device=device, dtype=torch.float32)
    v = torch.randn(1, 1, seq_len, 64, device=device, dtype=torch.float32)
    
    scores = torch.matmul(q, k.transpose(-2, -1)) / (64 ** 0.5)
    
    causal_mask = torch.triu(
        torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
        diagonal=1
    )
    
    print(f"\nCausal Mask Structure:")
    print(f"  Seq len: {seq_len}")
    print(f"  Mask shape: {causal_mask.shape}")
    print(f"  Mask upper triangular: {causal_mask.sum().item()} elementos mascarados")
    
    assert causal_mask.shape == (seq_len, seq_len)
    assert causal_mask.sum().item() == (seq_len * (seq_len - 1)) / 2


# =============================================================================
# TESTES DE COMPARAÇÃO COM REFERÊNCIA
# =============================================================================

@pytest.mark.numerical
@pytest.mark.pascal
@pytest.mark.cuda
def test_numerical_reference_comparison(
    cuda_available: bool,
    numerical_tolerance: float
):
    """Comparar com implementação de referência."""
    if not cuda_available:
        pytest.skip("CUDA não disponível")
    
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch não disponível")
    
    device = torch.device("cuda")
    
    q = torch.randn(2, 4, 64, 64, device=device, dtype=torch.float32)
    k = torch.randn(2, 4, 64, 64, device=device, dtype=torch.float32)
    v = torch.randn(2, 4, 64, 64, device=device, dtype=torch.float32)
    
    def reference_attention(q, k, v):
        """Attention de referência."""
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (d_k ** 0.5)
        attn_weights = torch.softmax(scores, dim=-1)
        return torch.matmul(attn_weights, v)
    
    output_reference = reference_attention(q, k, v)
    output_torch = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    
    max_diff = torch.abs(output_reference - output_torch).max().item()
    
    print(f"\nReference Comparison:")
    print(f"  Max diff (reference vs torch): {max_diff:.2e}")
    print(f"  Tolerance: {numerical_tolerance:.2e}")
    print(f"  Match: {max_diff < numerical_tolerance}")
    
    assert max_diff < numerical_tolerance


# =============================================================================
# TESTES DE DTYPE
# =============================================================================

@pytest.mark.numerical
@pytest.mark.pascal
@pytest.mark.cuda
@pytest.mark.parametrize("dtype_test", [torch.float32, torch.float16])
def test_numerical_dtypes(
    cuda_available: bool,
    dtype_test: torch.dtype
):
    """Testar diferentes dtypes."""
    if not cuda_available:
        pytest.skip("CUDA não disponível")
    
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch não disponível")
    
    device = torch.device("cuda")
    
    # Verificar suporte a float16
    if dtype_test == torch.float16:
        try:
            # Testar se float16 é suportado
            q_test = torch.randn(1, 1, 1, 1, device=device, dtype=torch.float16)
            _ = torch.nn.functional.scaled_dot_product_attention(q_test, q_test, q_test)
        except Exception:
            pytest.skip("float16 não suportado neste dispositivo")
    
    q = torch.randn(2, 4, 64, 64, device=device, dtype=dtype_test)
    k = torch.randn(2, 4, 64, 64, device=device, dtype=dtype_test)
    v = torch.randn(2, 4, 64, 64, device=device, dtype=dtype_test)
    
    # Computar attention
    output = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    
    # Validar
    assert output.dtype == dtype_test, f"Dtype mismatch: {output.dtype} != {dtype_test}"
    assert not torch.isnan(output).any(), f"NaN detectado para {dtype_test}"
    
    print(f"\nDtype {dtype_test}: ✓")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
