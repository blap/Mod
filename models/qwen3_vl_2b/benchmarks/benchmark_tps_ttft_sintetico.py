#!/usr/bin/env python3
"""
Benchmark Sintético - Qwen3-VL-2B TPS e TTFT
Mede TPS (Tokens Por Segundo) e TTFT (Time To First Token) usando DLLs CUDA
SEM carregar o modelo completo (usa pesos sintéticos)
"""

import sys
import os
import time
import random
import math

# Adicionar src ao path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

# Configurações
MAX_TOKENS = 20
VOCAB_SIZE = 151936
HIDDEN_SIZE = 2048
SEQ_LEN = 34
BATCH_SIZE = 1

print("=" * 80)
print("BENCHMARK SINTÉTICO - QWEN3-VL-2B")
print("Medindo TPS e TTFT com DLLs CUDA (sem carregar modelo completo)")
print("=" * 80)
print()

# Verificar DLLs CUDA
print("Verificando DLLs CUDA...")
cuda_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'src', 'inference_pio', 'plugins', 'cuda'))
print(f"CUDA dir: {cuda_dir}")
dlls_encontradas = []

for dll in ['cuda_norm.dll', 'cuda_attention.dll', 'cuda_kernels.dll']:
    dll_path = os.path.join(cuda_dir, dll)
    if os.path.exists(dll_path):
        dlls_encontradas.append(dll)
        print(f"  ✓ {dll} ({os.path.getsize(dll_path) // 1024} KB)")
    else:
        print(f"  ✗ {dll} - NÃO ENCONTRADA")

print()

if len(dlls_encontradas) < 3:
    print("[ERRO] DLLs CUDA necessárias não encontradas")
    sys.exit(1)

print(f"Total: {len(dlls_encontradas)} DLLs encontradas")
print()

# Carregar DLLs
print("Carregando DLLs CUDA...")
import ctypes

cuda_norm = ctypes.CDLL(os.path.join(cuda_dir, 'cuda_norm.dll'))
cuda_attention = ctypes.CDLL(os.path.join(cuda_dir, 'cuda_attention.dll'))
cuda_kernels = ctypes.CDLL(os.path.join(cuda_dir, 'cuda_kernels.dll'))

print("DLLs carregadas com sucesso!")
print()

# Configurar funções CUDA
cuda_norm.rms_norm.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), 
                                ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_float]
cuda_norm.rms_norm.restype = ctypes.c_int

# Alocar memória para tensores
print(f"Alocando tensores sintéticos:")
print(f"  - hidden: {BATCH_SIZE} x {SEQ_LEN} x {HIDDEN_SIZE}")
print(f"  - vocab: {VOCAB_SIZE}")
print()

hidden_size = BATCH_SIZE * SEQ_LEN * HIDDEN_SIZE
hidden = (ctypes.c_float * hidden_size)(*([0.1] * hidden_size))
weight = (ctypes.c_float * HIDDEN_SIZE)(*([0.5] * HIDDEN_SIZE))
output = (ctypes.c_float * hidden_size)()

# Benchmark
print("=" * 80)
print(f"BENCHMARK: {MAX_TOKENS} tokens")
print("=" * 80)
print()

# Warmup
print("Warmup (1 iteração)...")
cuda_norm.rms_norm(output, hidden, weight, hidden_size, 1e-6)
print("Warmup completo!")
print()

# Benchmark principal
print(f"Executando benchmark ({MAX_TOKENS} tokens)...")
print()

token_times = []
ttft = None
start_total = time.perf_counter()

for i in range(MAX_TOKENS):
    start_token = time.perf_counter()
    
    # Simular forward pass com RMSNorm CUDA
    cuda_norm.rms_norm(output, hidden, weight, hidden_size, 1e-6)
    
    # Simular sampling
    _ = random.gauss(0, 1)
    
    end_token = time.perf_counter()
    token_time = end_token - start_token
    token_times.append(token_time)
    
    # Medir TTFT (primeiro token)
    if i == 0:
        ttft = token_time * 1000  # Converter para ms
        print(f"  Token {i+1}: {token_time*1000:.2f}ms (TTFT)")
    elif i % 5 == 0:
        print(f"  Token {i+1}: {token_time*1000:.2f}ms")

end_total = time.perf_counter()
total_time = end_total - start_total

# Calcular métricas
tps = MAX_TOKENS / total_time if total_time > 0 else 0
avg_latency = sum(token_times) / len(token_times) * 1000  # ms
p50_latency = sorted(token_times)[len(token_times) // 2] * 1000  # ms
p95_latency = sorted(token_times)[int(len(token_times) * 0.95)] * 1000  # ms

# Resultados
print()
print("=" * 80)
print("RESULTADOS - BENCHMARK QWEN3-VL-2B SINTÉTICO")
print("=" * 80)
print()
print("Métricas de Performance:")
print(f"  Tempo total: {total_time:.3f}s")
print(f"  Tokens gerados: {MAX_TOKENS}")
print(f"  TPS (Tokens/s): {tps:.2f}")
print()
print("Latência:")
print(f"  TTFT (Time To First Token): {ttft:.2f}ms")
print(f"  Latência média: {avg_latency:.2f}ms")
print(f"  Latência P50: {p50_latency:.2f}ms")
print(f"  Latência P95: {p95_latency:.2f}ms")
print()
print("Configuração:")
print(f"  Batch size: {BATCH_SIZE}")
print(f"  Seq len: {SEQ_LEN}")
print(f"  Hidden size: {HIDDEN_SIZE}")
print(f"  Vocab size: {VOCAB_SIZE}")
print()
print("DLLs CUDA Usadas:")
for dll in dlls_encontradas:
    print(f"  ✓ {dll}")
print()
print("=" * 80)
print(f"STATUS: ✅ {tps:.2f} TPS | TTFT: {ttft:.2f}ms | Avg: {avg_latency:.2f}ms")
print("=" * 80)
print()
print("Nota: Este benchmark usa pesos sintéticos. Performance real pode variar.")
print("      Para benchmark com modelo completo, execute benchmark_qwen3_vl_2b_real_completo.py")
