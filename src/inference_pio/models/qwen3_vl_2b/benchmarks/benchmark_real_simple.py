#!/usr/bin/env python3
"""
Benchmarks do Modelo Qwen3-VL-2B - Versão Simplificada

Mede performance da estrutura do modelo e tokenizer sem carregamento de pesos.

Usage:
    python benchmark_real_simple.py
"""

import json
import os
import sys
import time
from typing import Any, Dict, Tuple

# Configuração
MODEL_PATH = os.environ.get("QWEN_MODEL_PATH", "H:/Qwen3-VL-2B-Instruct")
VOCAB_PATH = os.path.join(MODEL_PATH, "vocab.json")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


def get_hardware_info() -> Dict[str, Any]:
    """Obter informações de hardware."""
    hardware = {
        "cpu_threads": 0,
        "cuda_available": False,
        "cuda_devices": 0,
        "cuda_memory_mb": 0,
        "cuda_compute": 0,
        "recommended_gpu_layers": 0,
        "recommended_cpu_layers": 28,
        "estimated_tps": 0,
    }

    try:
        from inference_pio.plugins.common.hardware_config_wrapper import (
            get_cuda_compute_capability,
            get_cuda_device_count,
            get_cuda_memory_mb,
            get_estimated_tps,
            get_recommended_cpu_layers,
            get_recommended_cpu_threads,
            get_recommended_gpu_layers,
            is_cuda_available,
        )

        hardware["cpu_threads"] = get_recommended_cpu_threads()
        hardware["cuda_available"] = is_cuda_available()
        hardware["cuda_devices"] = get_cuda_device_count()
        hardware["cuda_memory_mb"] = get_cuda_memory_mb()
        hardware["cuda_compute"] = get_cuda_compute_capability()
        hardware["recommended_gpu_layers"] = get_recommended_gpu_layers()
        hardware["recommended_cpu_layers"] = get_recommended_cpu_layers()
        hardware["estimated_tps"] = get_estimated_tps()

    except Exception as e:
        print(f"[WARN] Hardware detection falhou: {e}")
        hardware["cpu_threads"] = 8
        hardware["estimated_tps"] = 25

    return hardware


def benchmark_tokenizer() -> Tuple[Any, Dict[str, float]]:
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
        "Inteligência artificial é fascinante.",
    ]

    total_tokens = 0
    total_chars = 0
    encode_time = 0

    print("\nBenchmark encode...")
    for prompt in test_prompts:
        start = time.perf_counter()
        tokens = tokenizer.encode(prompt)
        elapsed = time.perf_counter() - start

        total_tokens += len(tokens)
        total_chars += len(prompt)
        encode_time += elapsed
        print(f"  '{prompt[:40]}...': {len(tokens)} tokens em {elapsed * 1000:.2f}ms")

    encode_tps = total_tokens / encode_time if encode_time > 0 else 0
    print(
        f"\n[OK] Encode: {encode_tps:,.0f} tokens/s ({total_tokens} tokens em {encode_time * 1000:.2f}ms)"
    )

    # Decode
    test_token_lists = [
        [100, 200, 300, 400, 500],
        [1000, 2000, 3000, 4000, 5000, 6000],
        [10000, 20000, 30000, 40000],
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
    print(
        f"\n[OK] Decode: {decode_tps:,.0f} tokens/s ({total_decode_tokens} tokens em {decode_time * 1000:.2f}ms)"
    )

    return tokenizer, {
        "load_time": load_time,
        "encode_tps": encode_tps,
        "decode_tps": decode_tps,
    }


def benchmark_model_structure() -> Tuple[Any, Dict[str, float]]:
    """Benchmark de estrutura do modelo (sem pesos)."""
    print("\n" + "=" * 70)
    print("BENCHMARK: ESTRUTURA DO MODELO")
    print("=" * 70)

    from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
    from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel

    hardware = get_hardware_info()
    gpu_layers = hardware.get("recommended_gpu_layers", 0)
    device = "cuda" if hardware["cuda_available"] and gpu_layers > 0 else "cpu"

    print("\nHardware:")
    print(f"  CPU: {hardware['cpu_threads']} threads")
    print(f"  GPU: {'CUDA disponível' if hardware['cuda_available'] else 'Não disponível'}")
    if hardware["cuda_available"]:
        print(f"    - VRAM: {hardware['cuda_memory_mb']} MB")
        print(f"    - GPU layers: {gpu_layers}")
    print(f"  Device: {device}")
    print(f"  Estimated TPS: {hardware['estimated_tps']}")

    config = Qwen3VL2BConfig()

    # Criar modelo
    print("\nCriando modelo (strategy='standard', skip_weight_init=True)...")
    start = time.perf_counter()

    try:
        model = Qwen3VL2BModel(
            config,
            strategy="standard",
            device=device,
            gpu_layers=gpu_layers,
            skip_weight_init=True,
            skip_vision=True,
        )
        creation_time = time.perf_counter() - start

        print(f"[OK] Modelo criado: {creation_time:.3f}s")
        print(f"[OK] Camadas: {len(model.layers)}")
        print(f"[OK] Hidden size: {config.text_config.hidden_size}")
        print(f"[OK] Vocab size: {config.text_config.vocab_size}")

    except Exception as e:
        print(f"[ERRO] Falha ao criar modelo: {e}")
        import traceback

        traceback.print_exc()
        return None, {}

    # Forward pass benchmark
    print("\nBenchmark forward pass...")

    # Criar input dummy
    batch_size = 1
    seq_len = 64
    input_ids = [100 + i for i in range(seq_len)]

    from inference_pio.core.engine.backend import Tensor

    input_tensor = Tensor([batch_size, seq_len])
    input_tensor.load([float(x) for x in input_ids])

    # Warmup
    print("  Warmup...")
    try:
        _ = model.forward(input_tensor)
    except Exception as e:
        print(f"  [WARN] Warmup falhou: {e}")

    # Benchmark
    num_iterations = 5
    times = []

    print(f"  Running {num_iterations} iterations...")
    for i in range(num_iterations):
        start = time.perf_counter()
        try:
            model.forward(input_tensor)
            elapsed = time.perf_counter() - start
            times.append(elapsed)
            print(f"    Iteration {i + 1}: {elapsed * 1000:.2f}ms")
        except Exception as e:
            print(f"    Iteration {i + 1}: ERRO - {e}")
            times.append(float("inf"))

    valid_times = [t for t in times if t != float("inf")]
    if valid_times:
        avg_time = sum(valid_times) / len(valid_times)
        print(f"\n[OK] Forward pass avg: {avg_time * 1000:.2f}ms ({seq_len / avg_time:.0f} tokens/s)")
    else:
        avg_time = 0
        print("\n[WARN] Forward pass falhou")

    return model, {
        "creation_time": creation_time,
        "forward_pass_avg_ms": avg_time * 1000 if avg_time else 0,
        "forward_pass_tps": seq_len / avg_time if avg_time else 0,
        "device": device,
        "gpu_layers": gpu_layers,
    }


def benchmark_memory_usage() -> Dict[str, float]:
    """Benchmark de uso de memória."""
    print("\n" + "=" * 70)
    print("BENCHMARK: USO DE MEMÓRIA")
    print("=" * 70)

    # Usar resource para obter memória do processo (compatível com Windows e Linux)
    try:
        import resource
        # Linux/Mac
        usage = resource.getrusage(resource.RUSAGE_SELF)
        mem_before = usage.ru_maxrss / 1024  # KB para MB
    except ImportError:
        # Windows fallback - usar psutil se disponível, senão ctypes
        try:
            import psutil
            process = psutil.Process(os.getpid())
            mem_before = process.memory_info().rss / (1024 * 1024)  # bytes para MB
        except ImportError:
            # Fallback mínimo sem psutil
            mem_before = 0.0  # Não disponível sem psutil no Windows

    print(f"Memória antes: {mem_before:.2f} MB")

    # Criar modelo
    from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
    from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel

    config = Qwen3VL2BConfig()
    _model = Qwen3VL2BModel(  # noqa: F841
        config,
        strategy="standard",
        device="cpu",
        skip_weight_init=True,
        skip_vision=True,
    )

    # Memória depois
    mem_after = process.memory_info().rss / (1024 * 1024)
    print(f"Memória depois: {mem_after:.2f} MB")
    print(f"[OK] Modelo usa: {mem_after - mem_before:.2f} MB")

    return {
        "memory_before_mb": mem_before,
        "memory_after_mb": mem_after,
        "memory_used_mb": mem_after - mem_before,
    }


def run_all_benchmarks():
    """Rodar todos os benchmarks."""
    print("\n")
    print("=" * 70)
    print("BENCHMARKS QWEN3-VL-2B - ESTRUTURA DO MODELO")
    print("=" * 70)
    print(f"Model path: {MODEL_PATH}")
    print("=" * 70)
    print("\n")

    results = {}

    # Hardware
    hardware = get_hardware_info()
    results["hardware"] = hardware

    # Tokenizer
    tokenizer, tokenizer_results = benchmark_tokenizer()
    results["tokenizer"] = tokenizer_results

    # Modelo
    model, model_results = benchmark_model_structure()
    results["model"] = model_results

    # Memória
    memory_results = benchmark_memory_usage()
    results["memory"] = memory_results

    # Salvar resultados
    output_file = os.path.join(os.path.dirname(__file__), "benchmark_real_simple_results.json")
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

    if "model" in results and results["model"]:
        print("\nModelo:")
        print(f"  Creation: {results['model'].get('creation_time', 0):.3f}s")
        print(f"  Forward pass: {results['model'].get('forward_pass_avg_ms', 0):.2f}ms")
        print(f"  Forward TPS: {results['model'].get('forward_pass_tps', 0):,.0f}")
        print(f"  Device: {results['model'].get('device', 'unknown')}")
        print(f"  GPU layers: {results['model'].get('gpu_layers', 0)}")

    if "memory" in results and results["memory"]:
        print("\nMemória:")
        print(f"  Total: {results['memory'].get('memory_used_mb', 0):.2f} MB")

    if "hardware" in results and results["hardware"]:
        print("\nHardware:")
        print(f"  CPU: {results['hardware'].get('cpu_threads', 0)} threads")
        print(
            f"  CUDA: {'Disponível' if results['hardware'].get('cuda_available') else 'Não disponível'}"
        )
        print(f"  Estimated TPS: {results['hardware'].get('estimated_tps', 0)}")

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
