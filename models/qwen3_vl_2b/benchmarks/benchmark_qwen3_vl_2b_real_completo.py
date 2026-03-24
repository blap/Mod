#!/usr/bin/env python3
"""
Benchmark REAL QWEN3-VL-2B-Instruct
Mede TPS + TTFT (Time To First Token)
Usa inferência REAL do projeto com TODAS DLLs e otimizações
"""

import time
import sys
import os

# Adicionar src ao path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# ============================================================================
# CONFIGURAÇÕES
# ============================================================================

MODEL_PATH = os.environ.get('QWEN_MODEL_PATH', r'H:\Qwen3-VL-2B-Instruct')
MAX_TOKENS = 50
PROMPT = "Olá, como você está? Me conte uma história curta."

# ============================================================================
# BENCHMARK REAL COM INFERÊNCIA DO PROJETO
# ============================================================================

def benchmark_real():
    """Benchmark usando inferência REAL do Qwen3-VL-2B do projeto."""
    
    print("=" * 70)
    print("BENCHMARK REAL - QWEN3-VL-2B-INSTRUCT")
    print("Mede: TPS + TTFT (Time To First Token)")
    print("Usa TODAS DLLs e otimizações do projeto")
    print("=" * 70)
    print()
    
    # Verificar se modelo existe
    model_exists = os.path.exists(MODEL_PATH)
    print(f"Model path: {MODEL_PATH}")
    print(f"Modelo existe: {'SIM' if model_exists else 'NÃO'}")
    print()
    
    if not model_exists:
        print(f"[ERRO] Modelo não encontrado em {MODEL_PATH}")
        print("Configure QWEN_MODEL_PATH environment variable")
        return None
    
    try:
        # Importar inferência real do projeto
        print("Carregando inferência do projeto...")
        from inference_pio.models.qwen3_vl_2b import Inferencer
        
        print("Criando Inferencer...")
        print("  - Validando DLLs obrigatórias...")
        print("  - Detectando hardware...")
        print("  - Inicializando gerenciadores...")
        
        inferencer = Inferencer(
            model_path=MODEL_PATH,
            device='cuda',  # Usar CUDA
        )
        
        print("Inferencer criado!")
        print()
        
        # Benchmark de geração
        print(f"Benchmark: {MAX_TOKENS} tokens")
        print(f"Prompt: {PROMPT}")
        print()
        
        # Warmup
        print("Warmup (2 tokens)...")
        _ = inferencer.generate(PROMPT, max_tokens=2)
        print("Warmup completo!")
        print()
        
        # Benchmark real com medição de TTFT
        print(f"Executando benchmark ({MAX_TOKENS} tokens)...")
        print()
        
        tokens_generated = []
        ttft = None  # Time To First Token
        token_times = []  # Tempo de cada token
        
        start_total = time.perf_counter()
        
        # Gerar token por token para medir TTFT e latência
        output = inferencer.generate(
            PROMPT,
            max_tokens=MAX_TOKENS,
            stream=True,  # Stream para medir tempo por token
            callback=lambda token: measure_token(token, tokens_generated, token_times, start_total)
        )
        
        end_total = time.perf_counter()
        
        # Calcular métricas
        total_time = end_total - start_total
        num_tokens = len(tokens_generated)
        tps = num_tokens / total_time if total_time > 0 else 0
        avg_token_time = sum(token_times) / len(token_times) if token_times else 0
        
        print()
        print("=" * 70)
        print("RESULTADOS - INFERÊNCIA REAL QWEN3-VL-2B")
        print("=" * 70)
        print()
        print("Métricas de Performance:")
        print(f"  Tempo total: {total_time:.3f}s")
        print(f"  Tokens gerados: {num_tokens}")
        print(f"  TPS (Tokens/s): {tps:.3f}")
        print(f"  Tempo médio por token: {avg_token_time*1000:.2f}ms")
        print()
        print("Latência:")
        print(f"  TTFT (Time To First Token): {ttft*1000:.2f}ms" if ttft else "  TTFT: N/A")
        if len(token_times) > 1:
            print(f"  Latência p50: {sorted(token_times)[len(token_times)//2]*1000:.2f}ms")
            print(f"  Latência p99: {sorted(token_times)[int(len(token_times)*0.99)]:.2f}ms")
            print(f"  Latência máxima: {max(token_times)*1000:.2f}ms")
        print()
        print("Output:")
        print(f"  {output[:500]}..." if len(output) > 500 else f"  {output}")
        print()
        print("=" * 70)
        print(f"STATUS: ✅ {tps:.3f} TPS | TTFT: {ttft*1000:.2f}ms")
        print("=" * 70)
        
        return {
            'tps': tps,
            'ttft': ttft,
            'tokens': num_tokens,
            'total_time': total_time,
            'avg_token_time': avg_token_time,
        }
        
    except ImportError as e:
        print(f"[ERRO] Não foi possível importar inferência: {e}")
        import traceback
        traceback.print_exc()
        return None
        
    except Exception as e:
        print(f"[ERRO] Erro na inferência: {e}")
        import traceback
        traceback.print_exc()
        return None

# ============================================================================
# Callback para medir tempo por token
# ============================================================================

_start_time = None

def measure_token(token, tokens_generated, token_times, start_total):
    """Callback para medir tempo de cada token."""
    global _start_time
    
    tokens_generated.append(token)
    current_time = time.perf_counter()
    
    # Primeiro token - medir TTFT
    if len(tokens_generated) == 1:
        ttft = current_time - start_total
        token_times.append(ttft)
        print(f"  [TTFT] {ttft*1000:.2f}ms - Token 1")
    else:
        # Tokens subsequentes
        if len(token_times) > 0:
            token_time = current_time - (token_times[-1] if len(token_times) == 1 else sum(token_times[:-1]))
            token_times.append(token_time)
            print(f"  [Token {len(tokens_generated)}] {token_time*1000:.2f}ms")
    
    return True

# ============================================================================
# MAIN
# ============================================================================

def main():
    result = benchmark_real()
    
    if result:
        # Salvar resultado
        result_file = os.path.join(os.path.dirname(__file__), 'qwen3_vl_2b_benchmark_real_result.txt')
        with open(result_file, 'w', encoding='utf-8') as f:
            f.write("Qwen3-VL-2B-Instruct - Benchmark REAL\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"TPS: {result['tps']:.3f}\n")
            f.write(f"TTFT: {result['ttft']*1000:.2f}ms\n")
            f.write(f"Tokens: {result['tokens']}\n")
            f.write(f"Tempo total: {result['total_time']:.3f}s\n")
            f.write(f"Tempo médio por token: {result['avg_token_time']*1000:.2f}ms\n")
        
        print(f"\nResultado salvo em: {result_file}")
    else:
        print("\nBenchmark falhou!")
    
    return result

if __name__ == '__main__':
    main()
