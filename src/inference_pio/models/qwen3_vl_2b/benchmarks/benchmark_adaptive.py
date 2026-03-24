#!/usr/bin/env python3
"""
Benchmarks do Modelo Adaptativo.

ZERO dependências externas.
Benchmarks para ResourceManager, AdaptiveTensor e AdaptiveModel.

Usage:
    python benchmark_adaptive.py
    python -m inference_pio.models.qwen3_vl_2b.benchmarks.benchmark_adaptive
"""

import json
import os
import sys
import time

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


def benchmark_resource_manager_creation():
    """Benchmark de criação de ResourceManager."""
    print("=" * 70)
    print("BENCHMARK: CRIAÇÃO DE RESOURCEMANAGER")
    print("=" * 70)

    from inference_pio.core.engine.resource_manager import ResourceManager

    start = time.time()
    ResourceManager()
    elapsed = time.time() - start

    print(f"[OK] ResourceManager creation: {elapsed:.4f}s")

    return {"creation_time": elapsed}


def benchmark_adaptive_tensor_operations():
    """Benchmark de operações de AdaptiveTensor."""
    print("=" * 70)
    print("BENCHMARK: OPERAÇÕES DE ADAPTIVETENSOR")
    print("=" * 70)

    from inference_pio.core.engine.adaptive_tensor import AdaptiveTensor

    results = {}

    # Testar criação
    start = time.time()
    t1 = AdaptiveTensor([float(i) for i in range(100)], [10, 10])
    results["creation_time"] = time.time() - start
    print(f"[OK] Tensor creation: {results['creation_time']:.4f}s")

    # Testar add
    t2 = AdaptiveTensor([float(i * 2) for i in range(100)], [10, 10])
    start = time.time()
    t1.add(t2)
    results["add_time"] = time.time() - start
    print(f"[OK] Tensor add: {results['add_time']:.4f}s")

    # Testar softmax
    start = time.time()
    t1.softmax()
    results["softmax_time"] = time.time() - start
    print(f"[OK] Tensor softmax: {results['softmax_time']:.4f}s")

    # Testar swiglu
    start = time.time()
    t1.swiglu()
    results["swiglu_time"] = time.time() - start
    print(f"[OK] Tensor swiglu: {results['swiglu_time']:.4f}s")

    return results


def benchmark_adaptive_model_creation():
    """Benchmark de criação de modelo adaptativo."""
    print("=" * 70)
    print("BENCHMARK: CRIAÇÃO DE MODELO ADAPTATIVO")
    print("=" * 70)

    from inference_pio.models.qwen3_vl_2b.adaptive_model import AdaptiveQwen3VL2BModel
    from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig

    config = Qwen3VL2BConfig()

    start = time.time()
    _model = AdaptiveQwen3VL2BModel(config, model_path="", skip_weight_init=True)  # noqa: F841
    elapsed = time.time() - start

    print(f"[OK] Model creation: {elapsed:.4f}s")

    return {"creation_time": elapsed}


def benchmark_adaptive_forward():
    """Benchmark de forward pass adaptativo."""
    print("=" * 70)
    print("BENCHMARK: FORWARD PASS ADAPTATIVO")
    print("=" * 70)

    from inference_pio.core.engine.adaptive_tensor import AdaptiveTensor
    from inference_pio.models.qwen3_vl_2b.adaptive_model import AdaptiveQwen3VL2BModel
    from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig

    config = Qwen3VL2BConfig()
    model = AdaptiveQwen3VL2BModel(config, model_path="", skip_weight_init=True)

    # Criar input
    input_data = [float(i) for i in range(10)]
    input_tensor = AdaptiveTensor(input_data, [1, 10])

    # Forward pass
    start = time.time()
    model.forward(input_tensor)
    elapsed = time.time() - start

    print(f"[OK] Forward pass: {elapsed:.4f}s")

    return {"forward_time": elapsed}


def benchmark_adaptive_generate():
    """Benchmark de geração adaptativa."""
    print("=" * 70)
    print("BENCHMARK: GERAÇÃO ADAPTATIVA")
    print("=" * 70)

    from inference_pio.core.engine.adaptive_tensor import AdaptiveTensor
    from inference_pio.models.qwen3_vl_2b.adaptive_model import AdaptiveQwen3VL2BModel
    from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig

    config = Qwen3VL2BConfig()
    model = AdaptiveQwen3VL2BModel(config, model_path="", skip_weight_init=True)

    # Criar input
    input_data = [float(i) for i in range(10)]
    input_tensor = AdaptiveTensor(input_data, [1, 10])

    # Generate
    start = time.time()
    _output = model.generate(input_tensor, max_new_tokens=5)  # noqa: F841
    elapsed = time.time() - start

    print(f"[OK] Generate (5 tokens): {elapsed:.4f}s")

    return {"generate_time": elapsed}


def benchmark_memory_pressure():
    """Benchmark de verificação de pressão de memória."""
    print("=" * 70)
    print("BENCHMARK: VERIFICAÇÃO DE PRESSÃO DE MEMÓRIA")
    print("=" * 70)

    from inference_pio.plugins.common.memory_manager_wrapper import check_memory_pressure

    # Múltiplas verificações
    start = time.time()
    for _ in range(100):
        check_memory_pressure()
    elapsed = time.time() - start

    avg_time = elapsed / 100
    print(f"[OK] Memory pressure check (avg): {avg_time:.6f}s")

    return {"avg_check_time": avg_time, "total_time": elapsed}


def run_all_benchmarks():
    """Rodar todos os benchmarks."""
    print("\n")
    print("=" * 70)
    print("BENCHMARKS ADAPTATIVOS - QWEN3-VL-2B")
    print("=" * 70)
    print("\n")

    results = {
        "resource_manager": benchmark_resource_manager_creation(),
        "adaptive_tensor": benchmark_adaptive_tensor_operations(),
        "model_creation": benchmark_adaptive_model_creation(),
        "forward_pass": benchmark_adaptive_forward(),
        "generate": benchmark_adaptive_generate(),
        "memory_pressure": benchmark_memory_pressure(),
    }

    # Salvar resultados
    output_file = os.path.join(os.path.dirname(__file__), "benchmark_adaptive_results.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("RESUMO")
    print("=" * 70)
    print(f"ResourceManager creation: {results['resource_manager']['creation_time']:.4f}s")
    print("AdaptiveTensor operations:")
    print(f"  - Creation: {results['adaptive_tensor']['creation_time']:.4f}s")
    print(f"  - Add: {results['adaptive_tensor']['add_time']:.4f}s")
    print(f"  - Softmax: {results['adaptive_tensor']['softmax_time']:.4f}s")
    print(f"  - SwiGLU: {results['adaptive_tensor']['swiglu_time']:.4f}s")
    print(f"Model creation: {results['model_creation']['creation_time']:.4f}s")
    print(f"Forward pass: {results['forward_pass']['forward_time']:.4f}s")
    print(f"Generate (5 tokens): {results['generate']['generate_time']:.4f}s")
    print(f"Memory pressure check (avg): {results['memory_pressure']['avg_check_time']:.6f}s")
    print(f"\nResults saved to: {output_file}")
    print("=" * 70)

    return results


if __name__ == "__main__":
    results = run_all_benchmarks()

    # Exit with error if any benchmark failed
    if any(v is None for v in results.values()):
        sys.exit(1)

    sys.exit(0)
