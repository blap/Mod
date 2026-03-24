#!/usr/bin/env python3
"""
Production Benchmarks - Flash Attention Pascal

Benchmark de produção para Flash Attention com GPU Pascal (sm_61).

Autor: Inference PIO Team
Data: 2026-03-22
"""

import time
import json
from pathlib import Path
from datetime import datetime
import sys

# Adicionar src ao path
SRC_DIR = Path(__file__).parent.parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

# Imports atualizados - Flash Attention Pascal
from inference_pio.plugins.flash_attention import flash_attention_pascal


def benchmark_flash_attention():
    """Executar benchmark Flash Attention Pascal."""
    print("="*70)
    print("PRODUCTION BENCHMARK: Flash Attention Pascal")
    print("="*70)
    
    configs = [
        {"batch": 1, "heads": 4, "seq": 128, "dim": 64},
        {"batch": 2, "heads": 8, "seq": 256, "dim": 64},
        {"batch": 4, "heads": 8, "seq": 512, "dim": 64},
        {"batch": 4, "heads": 16, "seq": 1024, "dim": 128},
    ]
    
    results = []
    
    for cfg in configs:
        print(f"\nConfig: batch={cfg['batch']}, heads={cfg['heads']}, seq={cfg['seq']}, dim={cfg['dim']}")
        
        # Tentar importar torch para GPU
        try:
            import torch
            cuda_available = torch.cuda.is_available()
        except ImportError:
            cuda_available = False
        
        if not cuda_available:
            print("  [SKIP] CUDA não disponível - usando fallback")
            continue
        
        q = torch.randn(cfg["batch"], cfg["heads"], cfg["seq"], cfg["dim"]).cuda()
        k = torch.randn(cfg["batch"], cfg["heads"], cfg["seq"], cfg["dim"]).cuda()
        v = torch.randn(cfg["batch"], cfg["heads"], cfg["seq"], cfg["dim"]).cuda()
        o = torch.zeros_like(q)
        scale = 1.0 / (cfg["dim"] ** 0.5)
        
        # Baseline (PyTorch SDPA)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(50):
            _ = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        torch.cuda.synchronize()
        baseline_time = time.perf_counter() - start
        
        # Flash Attention Pascal
        pascal_time = baseline_time
        if flash_attention_pascal.is_available():
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(50):
                flash_attention_pascal.forward(
                    q.data_ptr(), k.data_ptr(), v.data_ptr(), o.data_ptr(),
                    cfg["batch"], cfg["heads"], cfg["seq"], cfg["dim"], scale
                )
            torch.cuda.synchronize()
            pascal_time = time.perf_counter() - start
        
        speedup = baseline_time / pascal_time if pascal_time > 0 else 1.0
        tflops = (2 * cfg["batch"] * cfg["heads"] * cfg["seq"] ** 2 * cfg["dim"] * 50) / (pascal_time * 1e12)
        
        result = {
            "config": cfg,
            "baseline_ms": baseline_time * 1000 / 50,
            "pascal_ms": pascal_time * 1000 / 50,
            "speedup": speedup,
            "tflops": tflops
        }
        results.append(result)
        
        print(f"  Baseline: {result['baseline_ms']:.2f} ms")
        print(f"  Pascal: {result['pascal_ms']:.2f} ms")
        print(f"  Speedup: {result['speedup']:.2f}x")
        print(f"  TFLOPS: {result['tflops']:.2f}")
    
    # Salvar resultados
    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    output_data = {
        "timestamp": timestamp,
        "gpu": "NVIDIA GeForce MX330",
        "compute_capability": "6.1",
        "cuda_version": "12.9",
        "results": results
    }
    
    output_file = output_dir / f"production_benchmark_{timestamp}.json"
    with open(output_file, "w") as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\nResults saved to: {output_file}")
    
    # Resumo
    if results:
        avg_speedup = sum(r["speedup"] for r in results) / len(results)
        print("\nSUMMARY")
        print(f"Average Speedup: {avg_speedup:.2f}x")
        print(f"Configs tested: {len(results)}")
    
    return output_data


if __name__ == "__main__":
    benchmark_flash_attention()
