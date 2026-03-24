#!/usr/bin/env python3
"""
Benchmarks Consolidados do Modelo Qwen3-VL-2B

Este script consolida todos os benchmarks principais.
"""

from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel
from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
from inference_pio.core.engine.backend import HAS_CUDA, Tensor
import json
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


def benchmark_components():
    """Benchmark de componentes individuais."""
    print("=" * 70)
    print("BENCHMARK DE COMPONENTES")
    print("=" * 70)

    config = Qwen3VL2BConfig()
    results = {}

    # Benchmark: Model creation
    start = time.time()
    model = Qwen3VL2BModel(config, skip_weight_init=True, skip_vision=True)
    elapsed = time.time() - start
    results["model_creation"] = elapsed
    print(f"Model creation: {elapsed:.4f}s")

    # Benchmark: Layer forward (single layer)
    if len(model.layers) > 0:
        layer = model.layers[0]
        hidden = Tensor([1, config.hidden_size], device="cpu")
        hidden.fill(0.01)

        start = time.time()
        for _ in range(10):
            _ = layer(hidden)
        elapsed = (time.time() - start) / 10
        results["layer_forward"] = elapsed
        print(f"Layer forward (avg): {elapsed:.4f}s")

    print()
    return results


def benchmark_inference():
    """Benchmark de inferência end-to-end."""
    print("=" * 70)
    print("BENCHMARK DE INFERÊNCIA")
    print("=" * 70)

    config = Qwen3VL2BConfig()
    model = Qwen3VL2BModel(config, skip_weight_init=True, skip_vision=True)

    results = {}

    # Benchmark: Forward pass completo
    input_ids = Tensor([1, 10], device="cpu")
    input_ids.load([float(i) for i in range(10)])

    start = time.time()
    for _ in range(10):
        _ = model.forward(input_ids)
    elapsed = (time.time() - start) / 10
    results["forward_pass"] = elapsed
    print(f"Forward pass (avg): {elapsed:.4f}s")

    print()
    return results


def benchmark_tps():
    """Benchmark de tokens por segundo."""
    print("=" * 70)
    print("BENCHMARK DE TOKENS POR SEGUNDO")
    print("=" * 70)

    config = Qwen3VL2BConfig()
    model = Qwen3VL2BModel(config, skip_weight_init=True, skip_vision=True)

    results = {}

    # Simular geração de tokens
    seq_len = 10
    input_ids = Tensor([1, seq_len], device="cpu")
    input_ids.load([float(i) for i in range(seq_len)])

    # Medir forward passes por segundo
    num_iterations = 10
    start = time.time()
    for _ in range(num_iterations):
        _ = model.forward(input_ids)
    elapsed = time.time() - start

    fps = num_iterations / elapsed
    results["forward_per_second"] = fps
    print(f"Forwards per second: {fps:.2f}")

    print()
    return results


def benchmark_memory():
    """Benchmark de uso de memória."""
    print("=" * 70)
    print("BENCHMARK DE MEMÓRIA")
    print("=" * 70)

    # Usar resource para obter memória do processo
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF)
    memory_before = usage.ru_maxrss / 1024  # KB para MB

    results = {}

    # Create model
    config = Qwen3VL2BConfig()
    _model = Qwen3VL2BModel(config, skip_weight_init=True, skip_vision=True)  # noqa: F841

    # Memory after
    usage = resource.getrusage(resource.RUSAGE_SELF)
    memory_after = usage.ru_maxrss / 1024

    results["model_memory"] = memory_after - memory_before
    results["total_memory"] = memory_after

    print(f"Model memory: {memory_after - memory_before:.2f} MB")
    print(f"Total memory: {memory_after:.2f} MB")

    print()
    return results


def run_all_benchmarks():
    """Rodar todos os benchmarks."""
    print("\n")
    print("=" * 70)
    print("BENCHMARK CONSOLIDADO - QWEN3-VL-2B")
    print("=" * 70)
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"CUDA Available: {HAS_CUDA}")
    print()

    all_results = {
        "date": datetime.now().isoformat(),
        "cuda_available": HAS_CUDA,
        "config": {"vocab_size": 151936, "hidden_size": 2048, "num_layers": 28},
    }

    # Run benchmarks
    all_results["components"] = benchmark_components()
    all_results["inference"] = benchmark_inference()
    all_results["tps"] = benchmark_tps()
    all_results["memory"] = benchmark_memory()

    # Save results
    output_file = os.path.join(os.path.dirname(__file__), "benchmark_results_consolidated.json")
    with open(output_file, "w") as f:
        json.dump(all_results, f, indent=2)

    print("=" * 70)
    print("BENCHMARK COMPLETO")
    print("=" * 70)
    print(f"Results saved to: {output_file}")
    print()

    return all_results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Benchmarks consolidados")
    parser.add_argument(
        "--mode",
        choices=["components", "inference", "tps", "memory", "all"],
        default="all",
        help="Modo de benchmark",
    )

    args = parser.parse_args()

    if args.mode == "all":
        run_all_benchmarks()
    elif args.mode == "components":
        benchmark_components()
    elif args.mode == "inference":
        benchmark_inference()
    elif args.mode == "tps":
        benchmark_tps()
    elif args.mode == "memory":
        benchmark_memory()
