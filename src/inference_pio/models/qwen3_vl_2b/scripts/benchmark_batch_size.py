#!/usr/bin/env python
"""
Benchmark de Batch Size - Versão Simplificada

Testa batch sizes maiores para medir throughput.
"""

from inference_pio.models.qwen3_vl_2b.model import create_qwen3_vl_2b_model
from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
from inference_pio.core.engine.backend import Tensor
import json
import os
import sys
import time
from datetime import datetime

# Suppress debug output
os.environ["PYTHONVERBOSE"] = "0"

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))


def test_batch_size(model, batch_size, seq_len=10):
    """Testar throughput para um batch size específico."""
    # Criar input
    input_ids = Tensor([batch_size, seq_len], device="cpu")
    input_ids.load([float(i % 100) for i in range(batch_size * seq_len)])

    # Forward pass
    start = time.time()
    model.forward(input_ids)
    elapsed = time.time() - start

    # Throughput
    total_tokens = batch_size * seq_len
    throughput = total_tokens / elapsed

    return elapsed, throughput


def main():
    print("=" * 70)
    print("BENCHMARK DE BATCH SIZE - THROUGHPUT")
    print("=" * 70)
    print()

    results = {"timestamp": datetime.now().isoformat(), "batch_tests": []}

    # Carregar modelo
    print("[1/3] Carregando modelo...")
    config = Qwen3VL2BConfig()
    config.text_config.num_hidden_layers = 28

    model = create_qwen3_vl_2b_model(config, device="cpu", skip_weight_init=True, skip_vision=True)
    print("  Modelo carregado (28 camadas)")
    print()

    # Testar batch sizes
    print("[2/3] Testando batch sizes...")
    print("-" * 70)
    print(f"{'Batch':<8} {'Tempo (s)':<12} {'Throughput (tok/s)':<20} {'Speedup':<10}")
    print("-" * 70)

    batch_sizes = [1, 2, 4, 8, 16]
    baseline_throughput = None

    for batch_size in batch_sizes:
        elapsed, throughput = test_batch_size(model, batch_size, seq_len=10)

        if baseline_throughput is None:
            baseline_throughput = throughput
            speedup = 1.0
        else:
            speedup = throughput / baseline_throughput

        results["batch_tests"].append(
            {
                "batch_size": batch_size,
                "time_s": elapsed,
                "throughput": throughput,
                "speedup": speedup,
            }
        )

        print(f"{batch_size:<8} {elapsed:<12.2f} {throughput:<20.2f} {speedup:<10.2f}x")

    print("-" * 70)
    print()

    # Melhor resultado
    best = max(results["batch_tests"], key=lambda x: x["throughput"])

    print("[3/3] Resultados:")
    print(f"  Melhor batch size: {best['batch_size']}")
    print(f"  Melhor throughput: {best['throughput']:.2f} tokens/s")
    print(f"  Speedup máximo: {best['speedup']:.2f}x")
    print()

    # Salvar resultados
    with open("benchmark_batch_size_resultados.json", "w") as f:
        json.dump(results, f, indent=2)

    print("Resultados salvos em: benchmark_batch_size_resultados.json")
    print()
    print("=" * 70)
    print("BENCHMARK CONCLUÍDO")
    print("=" * 70)


if __name__ == "__main__":
    main()
