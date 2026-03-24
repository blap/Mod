#!/usr/bin/env python3
"""
Benchmarks do Modelo Qwen3-VL-2B - Versão Mínima

Testa componentes individuais do modelo sem criar o modelo completo.

Usage:
    python benchmark_minimal.py
"""

import json
import os
import sys
import time

# Configuração
MODEL_PATH = os.environ.get("QWEN_MODEL_PATH", "H:/Qwen3-VL-2B-Instruct")
VOCAB_PATH = os.path.join(MODEL_PATH, "vocab.json")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


def get_hardware_info():
    """Obter informações de hardware."""
    hardware = {
        "cpu_threads": 8,
        "cuda_available": False,
        "cuda_memory_mb": 0,
        "estimated_tps": 25,
    }

    try:
        from inference_pio.plugins.common.hardware_config_wrapper import (
            get_cuda_memory_mb,
            get_estimated_tps,
            get_recommended_cpu_threads,
            is_cuda_available,
        )

        hardware["cpu_threads"] = get_recommended_cpu_threads()
        hardware["cuda_available"] = is_cuda_available()
        hardware["cuda_memory_mb"] = get_cuda_memory_mb()
        hardware["estimated_tps"] = get_estimated_tps()

    except Exception as e:
        print(f"[WARN] Hardware detection falhou: {e}")

    return hardware


def benchmark_tokenizer():
    """Benchmark de tokenizer."""
    print("=" * 70)
    print("BENCHMARK: TOKENIZER")
    print("=" * 70)

    from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

    # Load
    print("Carregando tokenizer...")
    start = time.time()
    try:
        tokenizer = Qwen3VLTokenizer(VOCAB_PATH)
        load_time = time.time() - start
        print(f"[OK] Tokenizer load: {load_time:.3f}s")
    except Exception as e:
        print(f"[ERRO] Tokenizer load falhou: {e}")
        return None, {}

    # Encode
    test_prompts = [
        "Hello, how are you?",
        "The quick brown fox jumps over the lazy dog.",
        "O rato roeu a roupa do rei de Roma.",
    ]

    total_tokens = 0
    encode_time = 0

    print("\nBenchmark encode...")
    for prompt in test_prompts:
        start = time.perf_counter()
        tokens = tokenizer.encode(prompt)
        elapsed = time.perf_counter() - start

        total_tokens += len(tokens)
        encode_time += elapsed
        print(f"  '{prompt[:30]}...': {len(tokens)} tokens em {elapsed * 1000:.2f}ms")

    encode_tps = total_tokens / encode_time if encode_time > 0 else 0
    print(f"\n[OK] Encode: {encode_tps:,.0f} tokens/s")

    # Decode
    test_token_lists = [
        [100, 200, 300, 400, 500],
        [1000, 2000, 3000, 4000, 5000],
    ]

    total_decode_tokens = 0
    decode_time = 0

    print("\nBenchmark decode...")
    for tokens in test_token_lists:
        start = time.perf_counter()
        tokenizer.decode(tokens)
        elapsed = time.perf_counter() - start

        total_decode_tokens += len(tokens)
        decode_time += elapsed
        print(f"  {len(tokens)} tokens em {elapsed * 1000:.2f}ms")

    decode_tps = total_decode_tokens / decode_time if decode_time > 0 else 0
    print(f"\n[OK] Decode: {decode_tps:,.0f} tokens/s")

    return tokenizer, {
        "load_time": load_time,
        "encode_tps": encode_tps,
        "decode_tps": decode_tps,
    }


def benchmark_tensor_ops():
    """Benchmark de operações de Tensor."""
    print("\n" + "=" * 70)
    print("BENCHMARK: TENSOR OPERATIONS")
    print("=" * 70)

    from inference_pio.core.engine.backend import Tensor

    sizes = [
        ([64, 512], "Small"),
        ([256, 1024], "Medium"),
    ]

    results = {}

    for shape, label in sizes:
        print(f"\n{label} {shape}:")

        # Create
        start = time.perf_counter()
        t = Tensor(shape)
        total_elements = 1
        for s in shape:
            total_elements *= s
        t.load([0.5] * total_elements)
        create_time = time.perf_counter() - start
        print(
            f"  Create + Load: {create_time * 1000:.2f}ms ({total_elements / create_time:,.0f} elem/s)"
        )

        # Add
        t2 = Tensor(shape)
        t2.load([0.3] * total_elements)

        start = time.perf_counter()
        try:
            t + t2
            add_time = time.perf_counter() - start
            print(f"  Add: {add_time * 1000:.2f}ms ({total_elements / add_time:,.0f} elem/s)")
        except Exception as e:
            print(f"  Add: ERRO - {e}")
            add_time = 0

        results[f"{label.lower()}_create_ms"] = create_time * 1000
        results[f"{label.lower()}_add_ms"] = add_time * 1000

    return results


def benchmark_rmsnorm():
    """Benchmark de RMSNorm."""
    print("\n" + "=" * 70)
    print("BENCHMARK: RMSNORM")
    print("=" * 70)

    from inference_pio.core.engine.backend import RMSNorm, Tensor

    hidden_sizes = [512, 1024]

    results = {}

    for hidden_size in hidden_sizes:
        print(f"\nHidden size: {hidden_size}")

        # Create
        start = time.perf_counter()
        norm = RMSNorm(hidden_size)
        create_time = time.perf_counter() - start
        print(f"  Create: {create_time * 1000:.2f}ms")

        # Forward
        batch_size = 1
        seq_len = 64
        x = Tensor([batch_size, seq_len, hidden_size])
        x.load([0.5] * (batch_size * seq_len * hidden_size))

        # Warmup
        try:
            _ = norm.forward(x)

            # Benchmark
            num_iterations = 10
            times = []

            for i in range(num_iterations):
                start = time.perf_counter()
                norm.forward(x)
                elapsed = time.perf_counter() - start
                times.append(elapsed)

            avg_time = sum(times) / len(times)
            print(f"  Forward (avg): {avg_time * 1000:.2f}ms")

            results[f"hidden_{hidden_size}_create_ms"] = create_time * 1000
            results[f"hidden_{hidden_size}_forward_ms"] = avg_time * 1000
        except Exception as e:
            print(f"  Forward: ERRO - {e}")
            results[f"hidden_{hidden_size}_create_ms"] = create_time * 1000
            results[f"hidden_{hidden_size}_forward_ms"] = 0

    return results


def benchmark_embedding():
    """Benchmark de Embedding."""
    print("\n" + "=" * 70)
    print("BENCHMARK: EMBEDDING")
    print("=" * 70)

    from inference_pio.core.engine.backend import Embedding, Tensor

    vocab_size = 151936
    hidden_size = 2048

    print(f"Vocab size: {vocab_size}, Hidden size: {hidden_size}")

    # Create
    print("Creating Embedding...")
    start = time.perf_counter()
    embed = Embedding(vocab_size, hidden_size)
    create_time = time.perf_counter() - start
    print(f"[OK] Create: {create_time * 1000:.2f}ms")

    # Forward
    batch_size = 1
    seq_len = 64
    input_ids = Tensor([batch_size, seq_len])
    input_ids.load([float(i % 1000) for i in range(batch_size * seq_len)])

    # Warmup
    _ = embed.forward(input_ids)

    # Benchmark
    num_iterations = 10
    times = []

    print(f"Running {num_iterations} iterations...")
    for i in range(num_iterations):
        start = time.perf_counter()
        embed.forward(input_ids)
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        print(f"  Iteration {i + 1}: {elapsed * 1000:.2f}ms")

    avg_time = sum(times) / len(times)
    print(f"\n[OK] Forward (avg): {avg_time * 1000:.2f}ms")

    return {
        "create_ms": create_time * 1000,
        "forward_avg_ms": avg_time * 1000,
    }


def run_all_benchmarks():
    """Rodar todos os benchmarks."""
    print("\n")
    print("=" * 70)
    print("BENCHMARKS QWEN3-VL-2B - VERSÃO MÍNIMA")
    print("=" * 70)
    print("\n")

    results = {}

    # Hardware
    hardware = get_hardware_info()
    results["hardware"] = hardware
    print("Hardware:")
    print(f"  CPU: {hardware['cpu_threads']} threads")
    print(f"  CUDA: {'Disponível' if hardware['cuda_available'] else 'Não disponível'}")
    if hardware["cuda_available"]:
        print(f"    VRAM: {hardware['cuda_memory_mb']} MB")
    print(f"  Estimated TPS: {hardware['estimated_tps']}")
    print()

    # Tokenizer
    tokenizer, tokenizer_results = benchmark_tokenizer()
    results["tokenizer"] = tokenizer_results

    # Tensor Ops
    tensor_results = benchmark_tensor_ops()
    results["tensor_ops"] = tensor_results

    # Salvar resultados
    output_file = os.path.join(os.path.dirname(__file__), "benchmark_minimal_results.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)

    # Resumo final
    print("\n" + "=" * 70)
    print("RESUMO FINAL")
    print("=" * 70)

    if "tokenizer" in results and results["tokenizer"]:
        print("\nTokenizer:")
        print(f"  Load: {results['tokenizer'].get('load_time', 0):.3f}s")
        print(f"  Encode TPS: {results['tokenizer'].get('encode_tps', 0):,.0f}")
        print(f"  Decode TPS: {results['tokenizer'].get('decode_tps', 0):,.0f}")

    if "tensor_ops" in results and results["tensor_ops"]:
        print("\nTensor Operations:")
        print(f"  Small Add: {results['tensor_ops'].get('small_add_ms', 0):.2f}ms")
        print(f"  Medium Add: {results['tensor_ops'].get('medium_add_ms', 0):.2f}ms")

    print("\n" + "=" * 70)
    print(f"Resultados salvos em: {output_file}")
    print("=" * 70)

    return results


if __name__ == "__main__":
    results = run_all_benchmarks()

    if results is None:
        print("\n[ERRO] Benchmarks falharam")
        sys.exit(1)

    print("\n[OK] Benchmarks completados com sucesso!")
