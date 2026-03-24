#!/usr/bin/env python
"""
Benchmark Comparativo GPU vs CPU - Fused Kernels
"""
import sys
import os
import time

sys.path.insert(0, os.path.abspath('src'))

print("=" * 70)
print("BENCHMARK COMPARATIVO: GPU vs CPU - FUSED KERNELS")
print("=" * 70)
print()

from inference_pio.models.qwen3_vl_2b.fused_ops import (
    FusedOperations,
    get_gpu_memory_mb,
    should_use_gpu
)
from inference_pio.core.engine.backend import Tensor

# Detectar hardware
gpu_mem = get_gpu_memory_mb()
print(f"Hardware:")
print(f"  GPU Memory: {gpu_mem} MB")
print(f"  GPU < 4GB: {gpu_mem < 4096}")
print(f"  Threshold offloading: 512 MB")
print()

# Configurar teste
print("Configuração do Benchmark:")
print("-" * 70)
tensor_configs = [
    ([1, 4, 256], "Pequeno"),
    ([1, 64, 512], "Médio"),
    ([1, 256, 1024], "Grande"),
]

iterations = 10

for tensor_shape, desc in tensor_configs:
    print(f"\nTeste: {desc} {tensor_shape}")
    print("-" * 70)
    
    # Criar tensores
    x = Tensor(tensor_shape, device='cpu')
    size = 1
    for dim in tensor_shape:
        size *= dim
    x.load([0.5] * size)
    
    hidden = tensor_shape[-1]
    weight = Tensor([hidden], device='cpu')
    weight.load([1.0] * hidden)
    
    linear_w = Tensor([hidden, hidden], device='cpu')
    linear_w.load([0.01] * (hidden * hidden))
    
    linear_b = Tensor([hidden], device='cpu')
    linear_b.load([0.0] * hidden)
    
    # Teste GPU (use_gpu=True)
    print(f"  Modo GPU (use_gpu=True):")
    try:
        start = time.time()
        for _ in range(iterations):
            result = FusedOperations.fused_rmsnorm_linear(
                x, weight, linear_w, linear_b, eps=1e-6, use_gpu=True
            )
        elapsed = time.time() - start
        ms_per_iter = (elapsed / iterations) * 1000
        print(f"    Tempo: {ms_per_iter:.2f}ms/op")
        print(f"    Status: OK")
    except Exception as e:
        print(f"    Erro: {str(e)[:50]}")
        print(f"    Status: FALLBACK CPU")
        elapsed_gpu = time.time() - start
    
    # Teste CPU (use_gpu=False)
    print(f"  Modo CPU (use_gpu=False):")
    try:
        start = time.time()
        for _ in range(iterations):
            result = FusedOperations.fused_rmsnorm_linear(
                x, weight, linear_w, linear_b, eps=1e-6, use_gpu=False
            )
        elapsed = time.time() - start
        ms_per_iter = (elapsed / iterations) * 1000
        print(f"    Tempo: {ms_per_iter:.2f}ms/op")
        print(f"    Status: OK")
    except Exception as e:
        print(f"    Erro: {str(e)[:50]}")
        elapsed_cpu = time.time() - start
    
    # Teste Auto (use_gpu=None)
    print(f"  Modo Auto (use_gpu=None):")
    try:
        start = time.time()
        for _ in range(iterations):
            result = FusedOperations.fused_rmsnorm_linear(
                x, weight, linear_w, linear_b, eps=1e-6, use_gpu=None
            )
        elapsed = time.time() - start
        ms_per_iter = (elapsed / iterations) * 1000
        print(f"    Tempo: {ms_per_iter:.2f}ms/op")
        print(f"    Status: OK")
    except Exception as e:
        print(f"    Erro: {str(e)[:50]}")

print()
print("=" * 70)
print("BENCHMARK CONCLUÍDO")
print("=" * 70)
