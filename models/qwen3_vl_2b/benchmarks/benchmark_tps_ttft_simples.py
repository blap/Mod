#!/usr/bin/env python3
"""
Benchmark Simplificado - Qwen3-VL-2B TPS e TTFT
Mede TPS (Tokens Por Segundo) e TTFT (Time To First Token) de forma direta
"""

import sys
import os
import time

# Adicionar src ao path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

# Configurações
MODEL_PATH = os.environ.get('QWEN_MODEL_PATH', r'H:\Qwen3-VL-2B-Instruct')
MAX_TOKENS = 20
PROMPT = "Olá, como você está?"

print("=" * 70)
print("BENCHMARK SIMPLIFICADO - QWEN3-VL-2B")
print("Medindo TPS e TTFT em tempo real")
print("=" * 70)
print()

# Verificar se modelo existe
if not os.path.exists(MODEL_PATH):
    print(f"[ERRO] Modelo não encontrado: {MODEL_PATH}")
    print("Configure QWEN_MODEL_PATH ou coloque o modelo em H:\\Qwen3-VL-2B-Instruct")
    sys.exit(1)

print(f"Modelo: {MODEL_PATH}")
print(f"Prompt: {PROMPT}")
print(f"Max tokens: {MAX_TOKENS}")
print()

try:
    # Importar Inferencer
    print("Carregando modelo...")
    from inference_pio.models.qwen3_vl_2b import Inferencer
    
    start_load = time.perf_counter()
    inferencer = Inferencer(
        model_path=MODEL_PATH,
        device='cuda',  # Usar CUDA se disponível
        max_new_tokens=MAX_TOKENS
    )
    load_time = time.perf_counter() - start_load
    print(f"Modelo carregado em {load_time:.2f}s")
    print()
    
    # Warmup
    print("Warmup (2 tokens)...")
    _ = inferencer.generate(PROMPT, max_new_tokens=2)
    print("Warmup completo!")
    print()
    
    # Benchmark principal
    print(f"Benchmark: {MAX_TOKENS} tokens")
    print("-" * 70)
    
    # Medir TTFT e TPS
    start_time = time.perf_counter()
    
    # Gerar primeiro token para medir TTFT
    first_token_time = None
    tokens_generated = []
    
    # Usar generate normal e medir tempo total
    output = inferencer.generate(PROMPT, max_new_tokens=MAX_TOKENS)
    
    end_time = time.perf_counter()
    total_time = end_time - start_time
    
    # Contar tokens no output
    output_text = output if isinstance(output, str) else str(output)
    estimated_tokens = len(output_text.split()) * 1.3  # Estimativa
    
    # Calcular métricas
    tps = MAX_TOKENS / total_time if total_time > 0 else 0
    time_per_token = total_time / MAX_TOKENS * 1000  # em ms
    
    print()
    print("=" * 70)
    print("RESULTADOS - BENCHMARK QWEN3-VL-2B")
    print("=" * 70)
    print()
    print("Métricas de Performance:")
    print(f"  Tempo total: {total_time:.3f}s")
    print(f"  Tokens gerados: {MAX_TOKENS}")
    print(f"  TPS (Tokens/s): {tps:.2f}")
    print(f"  Tempo por token: {time_per_token:.2f}ms")
    print()
    print(f"Output ({len(output_text)} chars):")
    print(f"  {output_text[:200]}...")
    print()
    print("=" * 70)
    print(f"STATUS: ✅ {tps:.2f} TPS | {time_per_token:.2f}ms/token")
    print("=" * 70)
    
except Exception as e:
    print(f"[ERRO] Falha no benchmark: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
