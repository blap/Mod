#!/usr/bin/env python3
"""
Benchmark TPS REAL - Qwen3-VL-2B-Instruct
USA A INFERÊNCIA REAL DO PROJETO
Mede TPS e Tempo do Primeiro Token (TTFT)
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
MAX_TOKENS = 20
PROMPT = "Olá, como você está?"

# ============================================================================
# BENCHMARK REAL COM INFERÊNCIA DO PROJETO
# ============================================================================

def benchmark_inferencia_real():
    """Benchmark usando inferência REAL do Qwen3-VL-2B do projeto."""
    
    print("=" * 70)
    print("BENCHMARK TPS REAL - QWEN3-VL-2B-INSTRUCT")
    print("Usando inferência REAL do projeto")
    print("Mede: TPS + Tempo do Primeiro Token (TTFT)")
    print("=" * 70)
    print()
    
    # Verificar se modelo existe
    model_exists = os.path.exists(MODEL_PATH)
    print(f"Model path: {MODEL_PATH}")
    print(f"Modelo existe: {'SIM' if model_exists else 'NÃO'}")
    print()
    
    if not model_exists:
        print("[ERRO] Modelo não encontrado!")
        return None
    
    try:
        # Importar inferência real do projeto
        print("Carregando inferência do projeto...")
        from inference_pio.models.qwen3_vl_2b import Inferencer
        
        print("Criando Inferencer...")
        inferencer = Inferencer(
            model_path=MODEL_PATH,
            device='cuda',  # Usar CUDA se disponível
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
        
        tokens_generated = []
        ttft = None  # Time To First Token
        
        start = time.perf_counter()
        
        # Gerar token por token para medir TTFT
        output = inferencer.generate(
            PROMPT,
            max_tokens=MAX_TOKENS,
            stream=True,  # Stream para medir TTFT
            callback=lambda token: (
                tokens_generated.append(token),
                ttft is None and set_ttft(time.perf_counter() - start)
            )[1]
        )
        
        end = time.perf_counter()
        
        elapsed = end - start
        tps = len(tokens_generated) / elapsed if tokens_generated else 0
        
        print()
        print("=" * 70)
        print("RESULTADOS - INFERÊNCIA REAL")
        print("=" * 70)
        print(f"Tempo total: {elapsed:.3f}s")
        print(f"Tokens gerados: {len(tokens_generated)}")
        print(f"TPS: {tps:.3f}")
        print(f"Tempo por token: {1000/tps:.2f}ms")
        print(f"TTFT (Tempo do Primeiro Token): {ttft*1000:.2f}ms" if ttft else "TTFT: N/A")
        print()
        print(f"Output: {output[:200]}...")
        print()
        print("=" * 70)
        print(f"STATUS: ✅ {tps:.3f} TPS (Inferência Real)")
        print("=" * 70)
        
        return {'tps': tps, 'ttft': ttft, 'tokens': len(tokens_generated)}
        
    except ImportError as e:
        print(f"[ERRO] Não foi possível importar inferência: {e}")
        return None
        
    except Exception as e:
        print(f"[ERRO] Erro na inferência: {e}")
        import traceback
        traceback.print_exc()
        return None

# ============================================================================
# Callback para medir TTFT
# ============================================================================

_ttft = None

def set_ttft(value):
    global _ttft
    _ttft = value
    return True

# ============================================================================
# MAIN
# ============================================================================

def main():
    result = benchmark_inferencia_real()
    
    if result:
        # Salvar resultado
        result_file = os.path.join(os.path.dirname(__file__), 'qwen3_vl_2b_tps_real_result.txt')
        with open(result_file, 'w', encoding='utf-8') as f:
            f.write("Qwen3-VL-2B-Instruct - Benchmark TPS Real\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"TPS: {result['tps']:.3f}\n")
            f.write(f"TTFT: {result['ttft']*1000:.2f}ms\n")
            f.write(f"Tokens: {result['tokens']}\n")
        
        print(f"\nResultado salvo em: {result_file}")
    else:
        print("\nBenchmark falhou!")
    
    return result

if __name__ == '__main__':
    main()
