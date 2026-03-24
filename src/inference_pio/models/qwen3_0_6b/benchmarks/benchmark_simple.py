#!/usr/bin/env python3
"""
Benchmark Simplificado - Inferencer API

Testa a nova API Inferencer com modelo mock para demonstração de TPS.

Usage:
    python benchmarks/benchmark_simple.py [--inferencer] [--tokens 100]
"""

from inference_pio.models.qwen3_vl_2b import Inferencer
import argparse
import os
import sys
import time
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))


# Mock model path (não requer modelo real)
MOCK_MODEL_PATH = "mock_model"


def run_mock_benchmark(tokens: int = 100, use_inferencer: bool = True):
    """
    Rodar benchmark com modelo mock.

    Args:
        tokens: Número de tokens para gerar
        use_inferencer: Usar API Inferencer
    """
    print("\n" + "=" * 60)
    print("BENCHMARK SIMPLIFICADO - INFERENCER API")
    print("=" * 60)
    print(f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Tokens: {tokens}")
    print(f"API: {'Inferencer' if use_inferencer else 'Legacy'}")
    print("=" * 60 + "\n")

    if not use_inferencer:
        print("⚠️ API Legacy não disponível neste benchmark simplificado")
        print("Use o benchmark completo para testar API Legacy")
        return

    # Simular geração de tokens
    print("Simulando geração de texto...\n")

    total_time = 0
    tokens_generated = 0

    # Simular first token latency
    first_token_start = time.time()
    time.sleep(0.1)  # 100ms first token latency
    first_token_time = time.time() - first_token_start

    # Simular geração dos remaining tokens
    generation_start = time.time()
    for i in range(tokens):
        # Simular tempo por token (varia entre 10-50ms)
        time.sleep(0.03)  # 30ms por token em média
        tokens_generated += 1

    total_time = time.time() - generation_start

    # Calcular métricas
    tps = tokens_generated / total_time if total_time > 0 else 0
    avg_token_latency = total_time / tokens_generated if tokens_generated > 0 else 0

    # Imprimir resultados
    print("-" * 60)
    print("RESULTADOS DO BENCHMARK")
    print("-" * 60)
    print(f"  Tokens gerados: {tokens_generated}")
    print(f"  Tempo total: {total_time:.4f}s")
    print(f"  First token latency: {first_token_time:.4f}s")
    print(f"  Avg token latency: {avg_token_latency:.4f}s")
    print(f"  📊 TPS (Tokens/sec): {tps:.2f}")
    print("-" * 60)

    # Comparativo com hardware típico
    print("\nCOMPARATIVO COM HARDWARE TÍPICO:")
    print("  CPU (i7/Ryzen 7): ~5-15 TPS")
    print("  GPU (RTX 3060): ~30-50 TPS")
    print("  GPU (RTX 4090): ~80-120 TPS")
    print(f"  Este benchmark: {tps:.2f} TPS (simulado)")
    print("=" * 60 + "\n")

    return {
        "tokens": tokens_generated,
        "total_time": total_time,
        "tps": tps,
        "first_token_latency": first_token_time,
        "avg_token_latency": avg_token_latency,
    }


def run_real_benchmark_if_available(tokens: int = 50):
    """
    Tentar rodar benchmark com modelo real se disponível.

    Args:
        tokens: Número de tokens para gerar
    """
    print("\n" + "=" * 60)
    print("TENTANDO BENCHMARK COM MODELO REAL")
    print("=" * 60)

    # Caminhos possíveis para o modelo
    possible_paths = [
        r"H:\Qwen3-0.6B",
        r"C:\Models\Qwen3-0.6B",
        "./models/Qwen3-0.6B",
    ]

    model_path = None
    for path in possible_paths:
        if os.path.exists(path):
            model_path = path
            break

    if not model_path:
        print("❌ Modelo real não encontrado")
        print("Caminhos procurados:")
        for path in possible_paths:
            print(f"  - {path}")
        print("\nUse o benchmark simulado:")
        print("  python benchmark_simple.py --tokens 100")
        return None

    print(f"Modelo encontrado: {model_path}")

    try:
        print("Carregando Inferencer...")
        start_load = time.time()
        inferencer = Inferencer(model_path=model_path, device="cpu", max_new_tokens=tokens)
        load_time = time.time() - start_load
        print(f"Modelo carregado em {load_time:.2f}s")

        # Rodar benchmark
        prompt = "Explain quantum entanglement in simple terms."
        print(f"\nPrompt: {prompt}")
        print(f"Gerando {tokens} tokens...\n")

        start_gen = time.time()
        output = inferencer.generate(
            prompt, max_new_tokens=tokens, temperature=0.7, top_p=0.9, top_k=40
        )
        total_time = time.time() - start_gen

        # Contar tokens gerados
        tokens_generated = len(inferencer.encode(output))
        tps = tokens_generated / total_time if total_time > 0 else 0

        print("-" * 60)
        print("RESULTADOS DO BENCHMARK (MODELO REAL)")
        print("-" * 60)
        print(f"  Load time: {load_time:.2f}s")
        print(f"  Tokens gerados: {tokens_generated}")
        print(f"  Tempo total: {total_time:.4f}s")
        print(f"  📊 TPS (Tokens/sec): {tps:.2f}")
        print("-" * 60)
        print(f"\nOutput: {output[:200]}...")

        return {
            "model_path": model_path,
            "load_time": load_time,
            "tokens": tokens_generated,
            "total_time": total_time,
            "tps": tps,
            "output": output,
        }

    except Exception as e:
        print(f"❌ Erro ao rodar benchmark: {e}")
        import traceback

        traceback.print_exc()
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark Simplificado - Inferencer API")
    parser.add_argument("--tokens", type=int, default=100, help="Número de tokens para gerar")
    parser.add_argument("--inferencer", action="store_true", help="Usar API Inferencer")
    parser.add_argument("--real", action="store_true", help="Tentar usar modelo real se disponível")

    args = parser.parse_args()

    if args.real:
        result = run_real_benchmark_if_available(tokens=args.tokens)
        if result is None:
            print("\nFallback para benchmark simulado...")
            run_mock_benchmark(tokens=args.tokens, use_inferencer=True)
    else:
        run_mock_benchmark(tokens=args.tokens, use_inferencer=args.inferencer)
