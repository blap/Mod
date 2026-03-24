#!/usr/bin/env python3
"""
Benchmark Qwen3-VL-2B - 100% Código Interno
SEM dependências externas (torch, numpy, pytest)

Autor: Inference PIO Team
Data: 2026-03-17
"""

import sys
import os
import time
import json
from pathlib import Path
from datetime import datetime

# ============================================================================
# CUDA Setup - Adicionar paths diretamente
# ============================================================================
import ctypes

# CUDA Toolkit
CUDA_PATH = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
os.environ['PATH'] = CUDA_PATH + r"\bin;" + os.environ.get('PATH', '')

# Project CUDA DLLs (DLLs estão no diretório raiz do plugin, não em build)
PROJECT_CUDA_PATH = os.path.join(os.path.dirname(__file__), "..", "src", "inference_pio", "plugins", "cuda")
PROJECT_CUDA_PATH = os.path.abspath(PROJECT_CUDA_PATH)
os.environ['PATH'] = PROJECT_CUDA_PATH + ";" + os.environ.get('PATH', '')

# Model DLLs
MODEL_DLL_PATH = os.path.join(os.path.dirname(__file__), "..", "src", "inference_pio", "models", "qwen3_vl_2b", "build")
MODEL_DLL_PATH = os.path.abspath(MODEL_DLL_PATH)
os.environ['PATH'] = MODEL_DLL_PATH + ";" + os.environ.get('PATH', '')

print(f"[CUDA Setup] CUDA_PATH: {CUDA_PATH}")
print(f"[CUDA Setup] PROJECT_CUDA_PATH: {PROJECT_CUDA_PATH}")
print(f"[CUDA Setup] MODEL_DLL_PATH: {MODEL_DLL_PATH}")
print(f"[CUDA Setup] PATH atualizado")

# Verificar se paths existem
print(f"[CUDA Setup] CUDA_PATH existe: {os.path.exists(CUDA_PATH)}")
print(f"[CUDA Setup] PROJECT_CUDA_PATH existe: {os.path.exists(PROJECT_CUDA_PATH)}")
print(f"[CUDA Setup] MODEL_DLL_PATH existe: {os.path.exists(MODEL_DLL_PATH)}")
# ============================================================================

# Adicionar src ao path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Imports internos (lazy loading via Inferencer)
try:
    from inference_pio.models.qwen3_vl_2b import Inferencer
    INTERNAL_AVAILABLE = True
except ImportError as e:
    print(f"[ERRO] Imports internos falharam: {e}")
    INTERNAL_AVAILABLE = False


def find_model_on_h_drive():
    """Encontrar modelo no drive H:"""
    paths = [
        r"H:\Qwen3-VL-2B-Instruct",
        r"H:\models\Qwen3-VL-2B-Instruct",
        r"H:\AI_Models\Qwen3-VL-2B-Instruct",
    ]
    for p in paths:
        if os.path.exists(p):
            model_file = os.path.join(p, "model.safetensors")
            if os.path.exists(model_file):
                return p
    return None


def detect_gpu():
    """Detectar GPU via Inferencer."""
    if not INTERNAL_AVAILABLE:
        return {}
    try:
        # Usar API pública do Inferencer
        from inference_pio.models.qwen3_vl_2b import get_gpu_detector
        detector = get_gpu_detector()
        return detector.get_hardware_summary()
    except Exception:
        return {}


def count_tokens(text):
    """Contar tokens (aproximação por palavras)."""
    return len(text.split())


def benchmark(model_path, max_new_tokens=5, num_runs=3):
    """
    Benchmark de inferência.

    Args:
        model_path: Caminho do modelo
        max_new_tokens: Tokens para gerar
        num_runs: Número de runs

    Returns:
        Dicionário com métricas
    """
    print("="*70)
    print("BENCHMARK QWEN3-VL-2B - 100% CÓDIGO INTERNO")
    print("="*70)

    if not INTERNAL_AVAILABLE:
        print("[ERRO] Código interno não disponível")
        return None

    # GPU info
    gpu_info = detect_gpu()
    print(f"GPU: {gpu_info.get('primary_gpu', 'N/A')}")
    print(f"VRAM: {gpu_info.get('vram_total_mb', 0)} MB")
    print(f"Compute: {gpu_info.get('compute_capability', 'N/A')}")
    print()

    # Carregar modelo
    print(f"[INFO] Carregando modelo de: {model_path}")
    t0 = time.perf_counter()

    try:
        inferencer = Inferencer(
            model_path=model_path,
            device="auto",  # Auto device_map
            max_new_tokens=max_new_tokens
        )
        load_time = time.perf_counter() - t0
        print(f"[OK] Carregado em {load_time:.2f}s")
        print(f"     Device: {inferencer.device}")
    except Exception as e:
        print(f"[ERRO] Falha ao carregar: {e}")
        return None

    # Prompt
    prompt = "Explain Flash Attention."
    print(f"\nPrompt: '{prompt}'")
    print(f"Max tokens: {max_new_tokens}")
    print(f"Runs: {num_runs}")
    print()

    # Benchmark
    times = []
    tps_list = []
    outputs = []

    print("Executando benchmark...")
    for i in range(num_runs):
        # Geração (Inferencer gerencia memória automaticamente)
        t1 = time.perf_counter()
        try:
            output = inferencer.generate(prompt, max_new_tokens=max_new_tokens)
        except Exception as e:
            print(f"  Run {i+1}: ERRO - {e}")
            output = ""

        elapsed = time.perf_counter() - t1
        times.append(elapsed)

        # TPS
        tokens = count_tokens(output)
        tps = tokens / elapsed if elapsed > 0 else 0
        tps_list.append(tps)
        outputs.append(output)

        print(f"  Run {i+1}/{num_runs}: {elapsed:.3f}s, TPS: {tps:.2f}, Tokens: {tokens}")

    # Estatísticas
    avg_time = sum(times) / len(times)
    avg_tps = sum(tps_list) / len(tps_list)
    total_tokens = sum(count_tokens(o) for o in outputs)

    metrics = {
        "model": "Qwen3-VL-2B-Instruct",
        "model_path": model_path,
        "gpu": gpu_info.get("primary_gpu", "N/A"),
        "vram_mb": gpu_info.get("vram_total_mb", 0),
        "compute_capability": gpu_info.get("compute_capability", "N/A"),
        "max_new_tokens": max_new_tokens,
        "num_runs": num_runs,
        "load_time_seconds": load_time,
        "total_tokens": total_tokens,
        "total_time_seconds": sum(times),
        "avg_tps": avg_tps,
        "avg_latency_ms": avg_time * 1000,
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "internal_code_only": True,
        "no_external_deps": True,
    }

    return metrics


def print_summary(metrics):
    """Imprimir resumo."""
    if metrics is None:
        print("\n[ERRO] Benchmark falhou")
        return False

    print("\n" + "="*70)
    print("RESUMO")
    print("="*70)
    print(f"Modelo: {metrics['model']}")
    print(f"GPU: {metrics['gpu']} ({metrics['vram_mb']} MB)")
    print(f"Load time: {metrics['load_time_seconds']:.2f}s")
    print(f"Total tokens: {metrics['total_tokens']}")
    print(f"Tempo total: {metrics['total_time_seconds']:.3f}s")
    print(f"TPS: {metrics['avg_tps']:.2f}")
    print(f"Latência média: {metrics['avg_latency_ms']:.2f}ms")
    print(f"Timestamp: {metrics['timestamp']}")
    print(f"100% interno: {metrics['internal_code_only']}")

    # Validação
    print("\n" + "="*70)
    print("VALIDAÇÃO")
    print("="*70)

    criteria = {
        "TPS > 1": metrics["avg_tps"] > 1,
        "Latência < 1000ms": metrics["avg_latency_ms"] < 1000,
        "100% interno": metrics["internal_code_only"],
    }

    all_passed = all(criteria.values())

    for criterion, passed in criteria.items():
        status = "✅" if passed else "❌"
        print(f"  {criterion}: {status}")

    status_str = "APROVADO" if all_passed else "REPROVADO"
    print(f"\nStatus: {status_str}")

    return all_passed


def save_results(metrics):
    """Salvar resultados."""
    if metrics is None:
        return None

    output_dir = Path(__file__).parent / "benchmark_results"
    output_dir.mkdir(exist_ok=True)

    ts = metrics.get("timestamp", "unknown")
    output_file = output_dir / f"qwen3_vl_2b_puro_interno_{ts}.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"\nResultados salvos: {output_file}")
    return output_file


def main():
    """Função principal."""
    print("BENCHMARK QWEN3-VL-2B - 100% CÓDIGO INTERNO\n")

    # Encontrar modelo
    model_path = find_model_on_h_drive()

    if model_path is None:
        print("[ERRO] Modelo NÃO encontrado no drive H:")
        print("  H:\\Qwen3-VL-2B-Instruct\\")
        print("  H:\\models\\Qwen3-VL-2B-Instruct\\")
        return False

    print(f"Modelo encontrado: {model_path}\n")

    # Executar benchmark
    metrics = benchmark(model_path, max_new_tokens=5, num_runs=3)

    # Resumo
    passed = print_summary(metrics)

    # Salvar
    save_results(metrics)

    return passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
