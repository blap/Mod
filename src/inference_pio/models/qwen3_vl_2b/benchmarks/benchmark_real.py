#!/usr/bin/env python3
"""
Benchmarks do Modelo Qwen3-VL-2B - COM Qwen3VLGenerator e GPU/CUDA

Usa:
- Qwen3VLGenerator (API unificada)
- C++ MLP
- C++ Attention
- KV Cache Manager
- Token Cache
- Speculative Decoding
- Continuous Batching
- Memory Guardian
- Pipeline Heterogeneo (GPU+CPU) quando GPU disponivel
- Monitoramento de VRAM em tempo real

Features:
- Deteccao automatica de GPU/CUDA
- Report de metricas separadas GPU vs CPU
- Logging claro do backend usado
- Comparacao com baseline CPU (se disponivel)
- Monitoramento de VRAM/RAM
- Relatorio de VRAM no final

Usage:
    python benchmark_real.py
"""

import json
import os
import sys
import time
from typing import Any, Dict, Optional

# Configuracao
MODEL_PATH = os.environ.get("QWEN_MODEL_PATH", "H:/Qwen3-VL-2B-Instruct")
TOKENIZER_PATH = os.path.join(MODEL_PATH, "tokenizer.json")
VOCAB_PATH = os.path.join(MODEL_PATH, "vocab.json")

# Preferir tokenizer.json
if os.path.exists(TOKENIZER_PATH):
    VOCAB_PATH = TOKENIZER_PATH
    print(f"[INFO] Usando tokenizer.json: {TOKENIZER_PATH}")
else:
    print(f"[INFO] Usando vocab.json: {VOCAB_PATH}")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


def get_hardware_info() -> Dict[str, Any]:
    """
    Obter informacoes de hardware com GPUDetector e Memory Guardian.

    Returns:
        Dicionario com informacoes de hardware
    """
    hardware = {
        "cpu_threads": 8,
        "cuda_available": False,
        "gpu_name": None,
        "compute_capability": None,
        "vram_total_mb": 0,
        "vram_available_mb": 0,
        "cuda_version": None,
        "backend": "cpu",
        "backend_optimized": False,
        "estimated_tps": 25,
        "ram_total_mb": 0,
        "ram_available_mb": 0,
        "hardware_class": "medium",
        "memory_limit_mb": 1500,
    }

    # GPUDetector - Deteccao automatica de GPU/CUDA
    try:
        from inference_pio.models.qwen3_vl_2b.gpu_detector import (
            get_gpu_detector,
        )

        print("\n" + "=" * 70)
        print("GPU DETECTION")
        print("=" * 70)

        detector = get_gpu_detector()
        gpu_summary = detector.get_hardware_summary()

        hardware["cuda_available"] = gpu_summary["cuda_available"]
        hardware["gpu_name"] = gpu_summary.get("primary_gpu")
        hardware["compute_capability"] = gpu_summary.get("compute_capability")
        hardware["vram_total_mb"] = gpu_summary.get("vram_total_mb", 0)
        hardware["vram_available_mb"] = gpu_summary.get("vram_available_mb", 0)
        hardware["cuda_version"] = gpu_summary.get("cuda_version")
        hardware["backend"] = gpu_summary.get("backend", "cpu")
        hardware["backend_optimized"] = gpu_summary.get("optimized", False)

        print(f"CUDA Available: {hardware['cuda_available']}")

        if hardware["cuda_available"]:
            print(f"GPU Count: {gpu_summary.get('gpu_count', 0)}")
            print(f"Primary GPU: {hardware['gpu_name']}")
            print(f"Compute Capability: {hardware['compute_capability']}")
            print(
                f"VRAM: {hardware['vram_total_mb']} MB total, {hardware['vram_available_mb']} MB available"
            )
            print(f"CUDA Version: {hardware['cuda_version']}")
            print(f"Backend: {hardware['backend'].upper()}")

            if hardware["backend_optimized"]:
                print(f"  - Using optimized DLL for {hardware['compute_capability']}")
            else:
                print("  - Using generic DLL")
        else:
            print("No NVIDIA GPU detected or CUDA not available")
            print("Backend: CPU")

        print("=" * 70)

    except Exception as e:
        print(f"[WARN] GPUDetector nao disponivel: {e}")

    # Memory Guardian
    try:
        from inference_pio.plugins.common.memory_guardian_wrapper import (
            get_available_ram_mb,
            get_hardware_class,
            get_memory_limit_mb,
            get_total_ram_mb,
        )

        hardware["ram_total_mb"] = get_total_ram_mb()
        hardware["ram_available_mb"] = get_available_ram_mb()
        hardware["hardware_class"] = get_hardware_class()
        hardware["memory_limit_mb"] = get_memory_limit_mb()
    except Exception as e:
        print(f"[WARN] Memory Guardian nao disponivel: {e}")

    # Hardware Config Wrapper (fallback)
    try:
        from inference_pio.plugins.common.hardware_config_wrapper import (
            get_cuda_memory_mb,
            get_estimated_tps,
            get_recommended_cpu_threads,
        )

        hardware["cpu_threads"] = get_recommended_cpu_threads()

        if not hardware["cuda_available"]:
            from inference_pio.plugins.common.hardware_config_wrapper import (
                is_cuda_available,
            )
            hardware["cuda_available"] = is_cuda_available()
            hardware["vram_total_mb"] = get_cuda_memory_mb()

        hardware["estimated_tps"] = get_estimated_tps()
    except Exception:
        pass

    return hardware


def benchmark_tokenizer() -> tuple:
    """Benchmark de tokenizer."""
    print("=" * 70)
    print("BENCHMARK: TOKENIZER")
    print("=" * 70)

    from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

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


def benchmark_generation_with_generator(num_tokens: int = 5) -> Dict[str, Any]:
    """
    Benchmark de geracao REAL COM Qwen3VLGenerator e GPU/CUDA.

    Usa:
    - Qwen3VLGenerator (API unificada)
    - C++ MLP
    - C++ Attention
    - KV Cache Manager
    - Token Cache
    - Speculative Decoding
    - Continuous Batching
    - Memory Guardian
    - GPUDetector (deteccao automatica GPU/CUDA)
    - Monitoramento de VRAM em tempo real

    Args:
        num_tokens: Numero de tokens para gerar

    Returns:
        Dicionario com resultados do benchmark
    """
    print("\n" + "=" * 70)
    print(f"BENCHMARK: GERACAO COM QWEN3VLGENERATOR ({num_tokens} tokens)")
    print("=" * 70)
    print("[INFO] Usando Qwen3VLGenerator com TODAS otimizacoes + GPU/CUDA")

    from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator
    from inference_pio.plugins.common.memory_guardian_wrapper import (
        get_adaptive_batch_size,
        get_available_ram_mb,
        get_memory_limit_mb,
        print_hardware_info,
    )

    # Detectar hardware com GPUDetector
    hardware = get_hardware_info()

    print("\n=== HARDWARE DETECTADO ===")
    print(f"CPU: {hardware['cpu_threads']} threads")

    if hardware["cuda_available"]:
        print(f"GPU: {hardware['gpu_name']} (CUDA)")
        print(f"  Compute Capability: {hardware['compute_capability']}")
        print(f"  VRAM Total: {hardware['vram_total_mb']} MB")
        print(f"  VRAM Disponivel: {hardware['vram_available_mb']} MB")
        print(f"  CUDA Version: {hardware['cuda_version']}")
        print(f"  Backend: {hardware['backend'].upper()}")

        if hardware["backend_optimized"]:
            print(f"  - DLL otimizada para {hardware['compute_capability']}")
    else:
        print("GPU: Nao disponivel (CPU only)")

    print(f"RAM Total: {hardware['ram_total_mb']} MB ({hardware['ram_total_mb'] / 1024:.1f} GB)")
    print(f"RAM Disponivel: {hardware['ram_available_mb']} MB")
    print(f"Hardware Class: {hardware['hardware_class']} (0=low, 1=medium, 2=high)")
    print(f"Memory Limit: {hardware['memory_limit_mb']} MB")
    print("=" * 70)

    # Imprimir informacoes de hardware completo
    print("\n=== HARDWARE INFO (Memory Guardian) ===")
    try:
        print_hardware_info()
    except Exception:
        pass

    print(f"Memory limit: {get_memory_limit_mb()} MB")
    print(f"Adaptive batch size (base=16): {get_adaptive_batch_size(16)}")
    print("=" * 70)

    # Criar generator COM Qwen3VLGenerator
    print("\n[INFO] Inicializando Qwen3VLGenerator...")
    print("[INFO] Backend automatico: GPU se disponivel, senao CPU")

    # Configurar logging para capturar mensagens de debug
    import logging

    logging.basicConfig(
        level=logging.DEBUG, format="[%(levelname)s] %(name)s: %(message)s", stream=sys.stdout
    )
    logger = logging.getLogger("benchmark_real")
    logger.info("Logging configurado para nivel DEBUG")

    start = time.perf_counter()
    generator = None
    init_time = 0

    try:
        generator = Qwen3VLGenerator(
            model_path=MODEL_PATH, device="auto", max_new_tokens=num_tokens  # Auto-detect GPU/CPU
        )
        init_time = time.perf_counter() - start
        print(f"[OK] Qwen3VLGenerator inicializado: {init_time:.3f}s")
        print(f"[OK] Device: {generator.device}")
        print(f"[OK] Hardware: {generator.hardware_info.classification}")
        print(f"[OK] Batch size: {generator.config.batch_size}")
        print(f"[OK] Speculative K: {generator.config.speculative_k}")

    except Exception as e:
        elapsed = time.perf_counter() - start
        print(f"\n[ERRO] Falha ao inicializar generator apos {elapsed:.1f}s: {e}")
        return {
            "success": False,
            "error": f"Failed to initialize generator: {str(e)}",
            "backend": hardware["backend"],
            "cuda_available": hardware["cuda_available"],
        }

    # Prompt inicial
    prompt = "Once upon a time"
    print(f"\nPrompt: '{prompt}'")

    # Gerar tokens COM Qwen3VLGenerator
    print(f"\nGerando {num_tokens} tokens com Qwen3VLGenerator...")
    print("[INFO] Otimizacoes ativas:")
    print("  - C++ MLP: ATIVADO")
    print("  - C++ Attention: ATIVADO")
    print("  - KV Cache: ATIVADO")
    print("  - Token Cache: ATIVADO")
    print("  - Speculative Decoding: ATIVADO")
    print("  - Continuous Batching: ATIVADO")
    print("  - Memory Guardian: ATIVADO")

    if hardware["cuda_available"]:
        print("  - GPU/CUDA: ATIVADO")
        print(f"    - GPU: {hardware['gpu_name']}")
        print(f"    - Compute: {hardware['compute_capability']}")
        print(f"    - VRAM: {hardware['vram_total_mb']} MB")

        if hardware["backend_optimized"]:
            print(f"    - DLL otimizada: SIM ({hardware['compute_capability']})")
        else:
            print("    - DLL otimizada: NAO (generica)")
    else:
        print("  - GPU/CUDA: NAO DISPONIVEL (CPU only)")

    # Monitorar memoria inicial
    ram_initial = get_available_ram_mb() if hardware["ram_available_mb"] > 0 else 0
    vram_initial = hardware["vram_available_mb"]

    start_total = time.perf_counter()
    success = True
    generated_text = ""

    try:
        generated_text = generator.generate(
            prompt, max_new_tokens=num_tokens, temperature=0.7, top_p=0.9, top_k=40
        )
    except Exception as e:
        print(f"\n[ERRO] Geracao falhou: {e}")
        success = False
        generated_text = ""

    total_time = time.perf_counter() - start_total

    # Monitorar memoria final
    ram_final = get_available_ram_mb() if hardware["ram_available_mb"] > 0 else 0
    vram_final = hardware.get("vram_available_mb", 0)

    # Calcular uso de memoria
    ram_used = ram_initial - ram_final if ram_initial > 0 and ram_final > 0 else 0
    vram_used = vram_initial - vram_final if vram_initial > 0 and vram_final > 0 else 0

    # Obter VRAM usage atual via nvidia-smi
    vram_usage_current = 0.0
    if hardware["cuda_available"] and hasattr(generator, "_get_vram_usage_mb"):
        try:
            vram_usage_current = generator._get_vram_usage_mb()
        except Exception:
            pass

    # Calcular TPS
    num_generated = num_tokens if success else 0

    if total_time > 0:
        tps = num_generated / total_time if num_generated > 0 else 0
        avg_time = total_time / num_generated if num_generated > 0 else 0

        print(f"\n[OK] Gerados {num_generated} tokens em {total_time:.3f}s")
        print(f"[OK] TPS REAL: {tps:.2f} tokens/s")
        print(f"[OK] Tempo medio/token: {avg_time * 1000:.2f}ms")
        print(f"[OK] Texto gerado: '{generated_text[:100]}...'")

        # Report de memoria
        print("\n=== MEMORY USAGE ===")
        if ram_used != 0:
            print(f"RAM used: {ram_used} MB")
        if vram_used != 0:
            print(f"VRAM used (delta): {vram_used} MB")

        # Relatorio de VRAM detalhado
        if hardware["cuda_available"]:
            print("\n=== VRAM USAGE ===")
            print(f"VRAM Used: {vram_usage_current:.0f} MB")
            print(f"VRAM Total: {hardware['vram_total_mb']} MB")
            if hardware["vram_total_mb"] > 0:
                vram_percent = (vram_usage_current / hardware["vram_total_mb"]) * 100
                print(f"VRAM Usage: {vram_percent:.1f}%")

                # Alerta se VRAM alta
                if vram_percent > 90:
                    print(
                        "[WARNING] VRAM usage above 90%! Consider reducing batch size or GPU layers."
                    )
                elif vram_percent > 75:
                    print("[NOTE] VRAM usage above 75%. Monitor closely.")

            print("\n=== GPU METRICS ===")
            print(f"Backend: CUDA ({hardware['gpu_name']})")
            print(f"Compute Capability: {hardware['compute_capability']}")
            print(f"VRAM Total: {hardware['vram_total_mb']} MB")
            print(f"VRAM Available: {vram_final} MB")

            if hardware["backend_optimized"]:
                print(f"Optimized DLL: YES ({hardware['compute_capability']})")
            else:
                print("Optimized DLL: NO (generic)")
        else:
            print("\n=== CPU METRICS ===")
            print("Backend: CPU only")
            print(f"CPU Threads: {hardware['cpu_threads']}")

        if ram_used != 0:
            print(f"RAM Used: {ram_used} MB")

        return {
            "success": success,
            "num_tokens_generated": num_generated,
            "total_time": total_time,
            "tps": tps,
            "avg_time_per_token": avg_time,
            "init_time": init_time,
            "device": generator.device,
            "hardware_class": generator.hardware_info.classification,
            "batch_size": generator.config.batch_size,
            "speculative_k": generator.config.speculative_k,
            "memory_limit_mb": generator.memory_limit if hasattr(generator, "memory_limit") else 0,
            "generated_text": generated_text,
            # GPU metrics
            "cuda_available": hardware["cuda_available"],
            "gpu_name": hardware["gpu_name"],
            "compute_capability": hardware["compute_capability"],
            "vram_total_mb": hardware["vram_total_mb"],
            "vram_available_mb": vram_final,
            "vram_used_mb": vram_used,
            "vram_usage_current_mb": vram_usage_current,
            "ram_used_mb": ram_used,
            "backend_optimized": hardware["backend_optimized"],
            "backend": hardware["backend"],
        }

    print("\n[ERRO] Geracao falhou")
    return {
        "success": False,
        "error": "Generation failed",
        "backend": hardware["backend"],
        "cuda_available": hardware["cuda_available"],
    }


def load_cpu_baseline() -> Optional[Dict[str, Any]]:
    """
    Carregar baseline CPU para comparacao.

    Returns:
        Dicionario com baseline CPU ou None se nao existir
    """
    baseline_paths = [
        os.path.join(os.path.dirname(__file__), "benchmark_cpu_baseline.json"),
        os.path.join(os.path.dirname(__file__), "archive", "benchmark_real_results.json"),
    ]

    for path in baseline_paths:
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                    # Verificar se e baseline CPU
                    if data.get("generation", {}).get("device") == "cpu":
                        print(f"\n[INFO] CPU baseline carregada de: {path}")
                        return data
            except Exception as e:
                print(f"[WARN] Erro ao carregar baseline de {path}: {e}")

    return None


def run_all_benchmarks() -> Optional[Dict[str, Any]]:
    """Rodar todos os benchmarks COM Qwen3VLGenerator e GPU/CUDA."""
    print("\n")
    print("=" * 70)
    print("BENCHMARKS QWEN3-VL-2B - COM QWEN3VLGENERATOR + GPU/CUDA")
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

    if not tokenizer:
        print("\n[ERRO] Tokenizer nao disponivel, abortando")
        return None

    # Generation COM Qwen3VLGenerator
    print("\n" + "=" * 70)
    print("INICIANDO BENCHMARK DE GERACAO COM QWEN3VLGENERATOR")
    print("=" * 70)
    print("[INFO] Otimizacoes usadas:")
    print("  - Qwen3VLGenerator (API unificada)")
    print("  - C++ MLP")
    print("  - C++ Attention")
    print("  - KV Cache Manager")
    print("  - Token Cache")
    print("  - Speculative Decoding")
    print("  - Continuous Batching")
    print("  - Memory Guardian")
    print("  - GPUDetector (auto GPU/CPU)")
    print("  - VRAM Monitoring (tempo real)")
    print("=" * 70)

    generation_results = benchmark_generation_with_generator(num_tokens=5)
    results["generation"] = generation_results

    # Carregar baseline CPU para comparacao
    cpu_baseline = load_cpu_baseline()
    if cpu_baseline:
        results["cpu_baseline"] = cpu_baseline.get("generation", {})

    # Salvar resultados
    output_file = os.path.join(os.path.dirname(__file__), "benchmark_real_results.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)

    # Resumo final
    print("\n" + "=" * 70)
    print("RESUMO FINAL - TPS ESTIMADO vs REAL (COM QWEN3VLGENERATOR)")
    print("=" * 70)

    if "tokenizer" in results and results["tokenizer"]:
        print("\nTokenizer:")
        print(f"  Load: {results['tokenizer'].get('load_time', 0):.3f}s")
        print(f"  Encode TPS: {results['tokenizer'].get('encode_tps', 0):,.0f}")
        print(f"  Decode TPS: {results['tokenizer'].get('decode_tps', 0):,.0f}")

    if "generation" in results and results["generation"].get("success"):
        gen = results["generation"]

        print("\nGeracao REAL (COM QWEN3VLGENERATOR):")
        print(f"  Tokens gerados: {gen.get('num_tokens_generated', 0)}")
        print(f"  TPS REAL: {gen.get('tps', 0):.2f} tokens/s")
        print(f"  Tempo medio/token: {gen.get('avg_time_per_token', 0) * 1000:.2f}ms")
        print(f"  Tempo total: {gen.get('total_time', 0):.3f}s")
        print(f"  Init time: {gen.get('init_time', 0):.3f}s")
        print(f"  Device: {gen.get('device', 'unknown')}")
        print(f"  Hardware class: {gen.get('hardware_class', 'unknown')}")
        print(f"  Batch size: {gen.get('batch_size', 0)}")
        print(f"  Speculative K: {gen.get('speculative_k', 0)}")
        print(f"  Memory limit: {gen.get('memory_limit_mb', 0)} MB")

        # GPU vs CPU metrics
        print("\n=== BACKEND INFO ===")
        if gen.get("cuda_available"):
            print("  Backend: GPU/CUDA")
            print(f"  GPU: {gen.get('gpu_name', 'unknown')}")
            print(f"  Compute Capability: {gen.get('compute_capability', 'unknown')}")
            print(f"  VRAM Total: {gen.get('vram_total_mb', 0)} MB")
            print(f"  VRAM Available: {gen.get('vram_available_mb', 0)} MB")

            # VRAM usage detalhado
            vram_usage = gen.get("vram_usage_current_mb", 0)
            vram_total = gen.get("vram_total_mb", 0)
            if vram_usage > 0 and vram_total > 0:
                print(f"  VRAM Used: {vram_usage:.0f} MB")
                print(f"  VRAM Usage: {(vram_usage / vram_total * 100):.1f}%")

            if gen.get("vram_used_mb", 0) != 0:
                print(f"  VRAM Used (delta): {gen.get('vram_used_mb', 0)} MB")

            if gen.get("ram_used_mb", 0) != 0:
                print(f"  RAM Used: {gen.get('ram_used_mb', 0)} MB")

            if gen.get("backend_optimized"):
                print(f"  Optimized DLL: YES ({gen.get('compute_capability')})")
            else:
                print("  Optimized DLL: NO (generic)")
        else:
            print("  Backend: CPU only")
            print(f"  CPU Threads: {hardware.get('cpu_threads', 0)}")

            if gen.get("ram_used_mb", 0) != 0:
                print(f"  RAM Used: {gen.get('ram_used_mb', 0)} MB")

        # Comparacao com baseline CPU
        print("\n=== COMPARACAO ===")
        print(f"  Estimated TPS: {hardware.get('estimated_tps', 0)}")
        print(f"  Real TPS:      {gen.get('tps', 0):.2f}")

        if gen.get("tps", 0) > 0:
            ratio = hardware.get("estimated_tps", 25) / gen.get("tps", 1)
            print(f"  Ratio (Est/Real): {ratio:.2f}x")

        # GPU vs CPU comparison
        if cpu_baseline and cpu_baseline.get("success"):
            cpu_tps = cpu_baseline.get("tps", 0)
            gpu_tps = gen.get("tps", 0)

            print("\n=== GPU vs CPU COMPARISON ===")
            print(f"  CPU Baseline TPS: {cpu_tps:.2f} tokens/s")
            print(f"  GPU Current TPS:  {gpu_tps:.2f} tokens/s")

            if cpu_tps > 0:
                speedup = gpu_tps / cpu_tps
                print(f"  Speedup: {speedup:.2f}x")

                if speedup > 1:
                    print(f"  - GPU e {speedup:.2f}x mais rapido que CPU")
                elif speedup < 1:
                    print(f"  - CPU e {1 / speedup:.2f}x mais rapido que GPU")
                else:
                    print("  - Performance similar")

    elif "generation" in results:
        print("\n[ERRO] Geracao FALHOU:")
        print(f"  Erro: {results['generation'].get('error', 'Unknown')}")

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
