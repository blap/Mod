"""
Flash Attention Benchmark - Qwen3-VL-2B

Benchmark Flash Attention CPU/CUDA
"""

import time
import sys
import os

sys.path.insert(0, os.path.abspath('src'))

print("Loading Flash Attention...")
try:
    from inference_pio.plugins.cpu.native_src.flash_attention_wrapper import flash_attention
    print("[OK] Flash Attention CPU loaded!")
except Exception as e:
    print(f"[WARN] Flash Attention CPU: {e}")
    flash_attention = None

print("\n" + "=" * 60)
print("FLASH ATTENTION BENCHMARK")
print("=" * 60)

if not flash_attention:
    print("\nFlash Attention not available - skipping benchmark")
    sys.exit(0)

configs = [
    (1, 64, 512, 8),
    (1, 256, 768, 12),
    (1, 576, 1024, 16),
]

for B, N, D, num_heads in configs:
    Q = [0.5] * (B * N * D)
    K = [0.5] * (B * N * D)
    V = [0.5] * (B * N * D)

    # Warmup
    print(f"\nWarming up [{B}, {N}, {D}], heads={num_heads}...")
    flash_attention(Q, K, V, B, N, D, num_heads)

    # Benchmark (5 iterations)
    iterations = 5
    print(f"Benchmarking ({iterations} iterations)...")
    start = time.perf_counter()
    for i in range(iterations):
        output = flash_attention(Q, K, V, B, N, D, num_heads)
        print(f"  Iteration {i+1}/{iterations}: OK (output size={len(output)})")
    elapsed = time.perf_counter() - start

    ms_per_iter = (elapsed / iterations) * 1000
    tensor_mb = (B * N * D * 4) / 1024 / 1024
    throughput = tensor_mb / (elapsed / iterations)

    print(f"\nResults for [{B}, {N}, {D}], heads={num_heads}:")
    print(f"  Time: {ms_per_iter:.2f}ms")
    print(f"  Throughput: {throughput:.2f} MB/s")

print("\n" + "=" * 60)
print("BENCHMARK COMPLETE")
print("=" * 60)
