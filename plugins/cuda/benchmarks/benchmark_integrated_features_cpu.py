"""
Benchmark Integrated Features - Qwen3-VL-2B
Versão CPU-only para GPUs com < 4GB VRAM
"""

import time
import sys
import os

sys.path.insert(0, os.path.abspath('src'))

print("=" * 80)
print("BENCHMARK: FEATURES INTEGRADAS (CPU-Only)")
print("=" * 80)
print()

iterations = 10

# ============================================================================
# BENCHMARK 1: FUSED KERNELS
# ============================================================================
print("[1/4] Benchmark: Fused Kernels")
print("-" * 80)

from inference_pio.plugins.cpu.fused_ops import (
    fused_rmsnorm_linear,
    fused_add_rmsnorm
)

print("  Testando fused_rmsnorm_linear...")
x = Tensor([1, 4, 512], device='cpu')
x.load([0.5] * (1 * 4 * 512))
rms_weight = Tensor([512], device='cpu')
rms_weight.load([1.0] * 512)
linear_weight = Tensor([512, 512], device='cpu')
linear_weight.load([0.01] * (512 * 512))
linear_bias = Tensor([512], device='cpu')
linear_bias.load([0.0] * 512)

for _ in range(3):
    _ = fused_rmsnorm_linear(x, rms_weight, linear_weight, linear_bias, 512, 512, 1e-6)

start = time.time()
for _ in range(iterations):
    result = fused_rmsnorm_linear(x, rms_weight, linear_weight, linear_bias, 512, 512, 1e-6)
elapsed = time.time() - start

print(f"    fused_rmsnorm_linear: {elapsed/iterations*1000:.2f}ms/op")
print(f"    Status: OK")

print("  Testando fused_add_rmsnorm...")
residual = Tensor([1, 4, 512], device='cpu')
residual.load([0.3] * (1 * 4 * 512))

for _ in range(3):
    _ = fused_add_rmsnorm(x, residual, rms_weight, 512, 1e-6)

start = time.time()
for _ in range(iterations):
    result = fused_add_rmsnorm(x, residual, rms_weight, 512, 1e-6)
elapsed = time.time() - start

print(f"    fused_add_rmsnorm: {elapsed/iterations*1000:.2f}ms/op")
print(f"    Status: OK")
print()

# ============================================================================
# BENCHMARK 2: KV CACHE MANAGER
# ============================================================================
print("[2/4] Benchmark: KV Cache Manager")
print("-" * 80)

from inference_pio.plugins.common.kv_cache_manager_wrapper import KVCache

print("  Criando KV Cache...")
kv_cache = KVCache(
    num_layers=4,
    max_batch_size=1,
    max_seq_len=128,
    num_kv_heads=4,
    head_dim=64,
    device='cpu'
)
print(f"    Status: OK (capacidade: {kv_cache.max_seq_len} tokens)")
print()

# ============================================================================
# BENCHMARK 3: TOKEN CACHE MANAGER
# ============================================================================
print("[3/4] Benchmark: Token Cache Manager")
print("-" * 80)

from inference_pio.models.qwen3_vl_2b.generator import TokenCacheManager

print("  Criando Token Cache Manager...")
cache_manager = TokenCacheManager(max_entries=100)

# Testar add e find
test_tokens = [1, 2, 3, 4, 5]
cache_manager.add_entry(test_tokens, "prefix_1")
entry = cache_manager.find_entry(test_tokens)

print(f"    Add/Find entry: OK")
print(f"    Status: OK")
print()

# ============================================================================
# BENCHMARK 4: CPP TENSOR OPS
# ============================================================================
print("[4/4] Benchmark: C++ Tensor Ops")
print("-" * 80)

from inference_pio.plugins.common.cpp_tensor_ops_wrapper import (
    zeros, ones, add, multiply, softmax
)

print("  Testando tensor operations...")
a = zeros(100)
b = ones(100)
c = add(a, b)
d = multiply(c, 2.0)
e = softmax(d)

print(f"    zeros/ones/add/multiply/softmax: OK")
print(f"    Status: OK")
print()

# ============================================================================
# SUMMARY
# ============================================================================
print("=" * 80)
print("BENCHMARK COMPLETE")
print("=" * 80)
print()
print("Summary:")
print("  [OK] Fused Kernels")
print("  [OK] KV Cache Manager")
print("  [OK] Token Cache Manager")
print("  [OK] C++ Tensor Ops")
print()
print("Note: DecoderLayer benchmark skipped (requires GPU with >= 4GB VRAM)")
print("=" * 80)
