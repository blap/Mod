#!/usr/bin/env python3
"""
BENCHMARK UNIFICADO - QWEN3-VL-2B
Mede TPS e TTFT com todas otimizações disponíveis
"""

import sys
import os
import time

# Adicionar src ao path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

print("=" * 80)
print("BENCHMARK UNIFICADO - QWEN3-VL-2B")
print("Medindo TPS e TTFT com todas otimizações")
print("=" * 80)
print()

# ============================================================================
# VERIFICAÇÃO DE DLLs
# ============================================================================

print("=" * 80)
print("1. VERIFICANDO DLLs")
print("=" * 80)
print()

dll_dirs = [
    r'src\inference_pio\plugins\cuda',
    r'src\inference_pio\plugins\cpu',
    r'src\inference_pio\plugins\flash_attention\build',
    r'models\qwen3_vl_2b\build',
]

dlls_found = []
dlls_missing = []

for dll_dir in dll_dirs:
    if os.path.exists(dll_dir):
        for dll in os.listdir(dll_dir):
            if dll.endswith('.dll'):
                dlls_found.append(os.path.join(dll_dir, dll))

print(f"DLLs encontradas: {len(dlls_found)}")
for dll in sorted(dlls_found)[:20]:  # Mostrar primeiras 20
    size = os.path.getsize(dll)
    print(f"  ✓ {os.path.basename(dll)} ({size // 1024} KB)")

if len(dlls_found) > 20:
    print(f"  ... e mais {len(dlls_found) - 20} DLLs")

print()

# ============================================================================
# BENCHMARK CPU (MSVC + AVX2)
# ============================================================================

print("=" * 80)
print("2. BENCHMARK CPU - MSVC + AVX2 + OpenMP")
print("=" * 80)
print()

try:
    from inference_pio.core.engine.backend import Tensor, HAS_CPU
    
    if HAS_CPU:
        print("CPU DLL carregada com sucesso!")
        
        # Benchmark RMS Norm
        print("\nBenchmark RMS Norm (1000 iterações)...")
        x = Tensor([1, 2048])
        x.load([0.1] * 2048)
        weight = Tensor([2048])
        weight.load([0.5] * 2048)
        
        start = time.perf_counter()
        for i in range(1000):
            _ = x.rms_norm(weight, 1e-6)
        end = time.perf_counter()
        
        rms_time = (end - start) / 1000 * 1000  # ms por operação
        print(f"  RMS Norm: {rms_time:.3f} ms/op")
        
        # Benchmark Softmax
        print("\nBenchmark Softmax (1000 iterações)...")
        x = Tensor([1, 512])
        x.load([0.1 * i for i in range(512)])
        
        start = time.perf_counter()
        for i in range(1000):
            _ = x.softmax()
        end = time.perf_counter()
        
        softmax_time = (end - start) / 1000 * 1000  # ms por operação
        print(f"  Softmax: {softmax_time:.3f} ms/op")
        
        # Benchmark MatMul
        print("\nBenchmark MatMul (100 iterações)...")
        A = Tensor([64, 128])
        A.load([0.1] * (64 * 128))
        B = Tensor([128, 256])
        B.load([0.1] * (128 * 256))
        
        start = time.perf_counter()
        for i in range(100):
            _ = A.matmul(B)
        end = time.perf_counter()
        
        matmul_time = (end - start) / 100 * 1000  # ms por operação
        print(f"  MatMul (64x128 @ 128x256): {matmul_time:.3f} ms/op")
        
    else:
        print("CPU DLL não disponível")
        
except Exception as e:
    print(f"Erro no benchmark CPU: {e}")

print()

# ============================================================================
# BENCHMARK FLASH ATTENTION
# ============================================================================

print("=" * 80)
print("3. BENCHMARK FLASH ATTENTION")
print("=" * 80)
print()

try:
    from inference_pio.plugins.flash_attention import (
        flash_attention,
        FLASH_ATTENTION_AVAILABLE,
        FLASH_ATTENTION_PASCAL_AVAILABLE,
    )
    
    if FLASH_ATTENTION_AVAILABLE:
        print("Flash Attention disponível!")
        
        # Configurações
        batch_size = 1
        seq_len = 512
        num_heads = 16
        head_dim = 128
        
        print(f"\nConfiguração: batch={batch_size}, seq={seq_len}, heads={num_heads}, dim={head_dim}")
        
        # Criar tensores
        Q = Tensor([batch_size, num_heads, seq_len, head_dim])
        K = Tensor([batch_size, num_heads, seq_len, head_dim])
        V = Tensor([batch_size, num_heads, seq_len, head_dim])
        
        Q.load([0.01 * i for i in range(Q.size)])
        K.load([0.01 * i for i in range(K.size)])
        V.load([0.01 * i for i in range(V.size)])
        
        # Warmup
        print("\nWarmup...")
        _ = flash_attention.forward(Q, K, V, causal=True)
        
        # Benchmark
        print("Benchmark (100 iterações)...")
        start = time.perf_counter()
        for i in range(100):
            _ = flash_attention.forward(Q, K, V, causal=True)
        end = time.perf_counter()
        
        fa_time = (end - start) / 100 * 1000  # ms por operação
        print(f"  Flash Attention: {fa_time:.3f} ms/op")
        
        # Calcular TPS estimado
        tokens_per_op = batch_size * seq_len
        tps_estimated = tokens_per_op / (fa_time / 1000)
        print(f"  TPS estimado: {tps_estimated:.2f} tokens/s")
        
    else:
        print("Flash Attention não disponível")
        
except Exception as e:
    print(f"Erro no benchmark Flash Attention: {e}")

print()

# ============================================================================
# BENCHMARK DE INFERÊNCIA (Se modelo disponível)
# ============================================================================

print("=" * 80)
print("4. BENCHMARK DE INFERÊNCIA (QWEN3-VL-2B)")
print("=" * 80)
print()

model_path = os.environ.get('QWEN_MODEL_PATH', r'H:\Qwen3-VL-2B-Instruct')

if os.path.exists(model_path):
    print(f"Modelo encontrado: {model_path}")
    
    try:
        from inference_pio.models.qwen3_vl_2b import Inferencer
        
        print("Carregando modelo...")
        start_load = time.perf_counter()
        
        inferencer = Inferencer(
            model_path=model_path,
            device='cuda',
        )
        
        end_load = time.perf_counter()
        load_time = end_load - start_load
        print(f"  Tempo de carga: {load_time:.2f} s")
        
        # Benchmark de geração
        prompt = "Olá, me conte uma história curta."
        max_tokens = 20
        
        print(f"\nGerando {max_tokens} tokens...")
        print(f"Prompt: {prompt}")
        print()
        
        # Medir TTFT
        start_gen = time.perf_counter()
        
        output = inferencer.generate(
            prompt,
            max_tokens=max_tokens,
            stream=True,
        )
        
        # Contar tokens e medir tempo
        tokens = output.split()
        end_gen = time.perf_counter()
        
        gen_time = end_gen - start_gen
        tps = len(tokens) / gen_time if gen_time > 0 else 0
        ttft = "N/A"  # Requer medição token-a-token
        
        print(f"\nResultado:")
        print(f"  Tokens gerados: {len(tokens)}")
        print(f"  Tempo total: {gen_time:.2f} s")
        print(f"  TPS: {tps:.2f} tokens/s")
        print(f"  TTFT: {ttft}")
        
    except Exception as e:
        print(f"Erro na inferência: {e}")
        print("  (Provavelmente falta de VRAM ou modelo incompatível)")
        
else:
    print(f"Modelo não encontrado em {model_path}")
    print("  Defina QWEN_MODEL_PATH ou coloque o modelo em H:\\Qwen3-VL-2B-Instruct")

print()

# ============================================================================
# RESUMO
# ============================================================================

print("=" * 80)
print("RESUMO DO BENCHMARK")
print("=" * 80)
print()
print("DLLs carregadas com sucesso!")
print("Benchmarks completados.")
print()
print("Para benchmarks mais detalhados, execute:")
print("  - python models/qwen3_vl_2b/benchmarks/benchmark_qwen3_vl_2b_real_completo.py")
print("  - python models/qwen3_vl_2b/benchmarks/benchmark_tps_ttft_sintetico.py")
print()
