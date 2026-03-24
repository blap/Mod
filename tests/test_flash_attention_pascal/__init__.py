"""
===============================================================================
Testes TDD - Flash Attention Pascal Emulation
===============================================================================

@package test_flash_attention_pascal

@brief Suite completa de testes TDD para emulações Pascal e Flash Attention

@details
Este pacote contém uma suite abrangente de testes TDD para:
- TMA (Tensor Memory Accelerator) Emulation
- WGMMMA (Wave Gemm Matrix Multiply) Emulation
- Pipeline Emulation (Software Pipelining)
- Flash Attention 1 Optimized kernels
- Benchmarks de performance

Arquitetura Alvo: sm_61 (Pascal - GTX 10xx)
CUDA: 12.9+

Estrutura do Pacote:
====================

conftest.py
    Fixtures compartilhados para todos os testes
    - Dispositivo CUDA
    - Dados de teste
    - Tolerâncias numéricas
    - Configurações de pipeline

test_tma_emulation.py
    Testes para TMA Emulation
    - Criação e validação de descritores
    - Copy operations (global ↔ shared)
    - Async operations e wait mechanisms
    - Double/Triple buffering

test_wgmma_emulation.py
    Testes para WGMMMA Emulation
    - Criação de operandos
    - Matrix multiply básico
    - Diferentes shapes e dimensões
    - Validação numérica
    - Tensor Core emulation

test_pipeline_emulation.py
    Testes para Pipeline Emulation
    - Double/Triple buffering
    - Producer-Consumer synchronization
    - Barrier synchronization
    - Overlap de copy e compute

test_pascal_kernels.py
    Testes para kernels Pascal otimizados
    - Flash Attention 1 Optimized
    - Occupancy analysis
    - Shared memory usage
    - Validação numérica

test_benchmarks.py
    Benchmarks de performance
    - TMA copy performance
    - WGMMMA matmul performance
    - Pipeline throughput
    - Scaling analysis

Executando os Testes:
=====================

# Todos os testes
pytest tests/test_flash_attention_pascal/ -v

# Apenas testes TMA
pytest tests/test_flash_attention_pascal/test_tma_emulation.py -v

# Apenas testes WGMMMA
pytest tests/test_flash_attention_pascal/test_wgmma_emulation.py -v

# Apenas benchmarks (lentos)
pytest tests/test_flash_attention_pascal/test_benchmarks.py -v -m benchmark

# Com coverage
pytest tests/test_flash_attention_pascal/ --cov=src/inference_pio/plugins/flash_attention

# Testes específicos por marcação
pytest tests/test_flash_attention_pascal/ -m cuda
pytest tests/test_flash_attention_pascal/ -m numerical
pytest tests/test_flash_attention_pascal/ -m slow

Marcações Disponíveis:
======================
- cuda: Testes que requerem dispositivo CUDA
- pascal: Testes específicos para Pascal (sm_61)
- slow: Testes lentos (benchmarks)
- numerical: Testes de validação numérica
- performance: Testes de performance

@author Inference PIO Team
@date 2026-03-16
===============================================================================
"""

__version__ = "1.0.0"
__author__ = "Inference PIO Team"

# Imports de utilitários compartilhados
from .conftest import (
    # Fixtures de dispositivo
    cuda_device,
    cuda_available,
    compute_capability,
    is_pascal_gpu,
    
    # Fixtures de dados
    tile_size,
    small_tile_size,
    large_tile_size,
    matrix_a,
    matrix_b,
    matrix_c,
    sequential_matrix,
    identity_matrix,
    
    # Fixtures de tolerância
    tolerance,
    loose_tolerance,
    strict_tolerance,
    
    # Fixtures de pipeline
    num_stages,
    double_buffering_stages,
    triple_buffering_stages,
    
    # Fixtures de Flash Attention
    flash_attention_params,
    small_flash_attention_params,
    query_matrix,
    key_matrix,
    value_matrix,
    
    # Utilitários
    compare_matrices,
    matrix_multiply_reference,
    print_matrix_debug,
)

__all__ = [
    # Fixtures de dispositivo
    "cuda_device",
    "cuda_available",
    "compute_capability",
    "is_pascal_gpu",
    
    # Fixtures de dados
    "tile_size",
    "small_tile_size",
    "large_tile_size",
    "matrix_a",
    "matrix_b",
    "matrix_c",
    "sequential_matrix",
    "identity_matrix",
    
    # Fixtures de tolerância
    "tolerance",
    "loose_tolerance",
    "strict_tolerance",
    
    # Fixtures de pipeline
    "num_stages",
    "double_buffering_stages",
    "triple_buffering_stages",
    
    # Fixtures de Flash Attention
    "flash_attention_params",
    "small_flash_attention_params",
    "query_matrix",
    "key_matrix",
    "value_matrix",
    
    # Utilitários
    "compare_matrices",
    "matrix_multiply_reference",
    "print_matrix_debug",
]
