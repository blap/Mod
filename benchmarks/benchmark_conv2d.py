"""
Conv2d Benchmark - Comparativo de Performance

Compara a implementacao C++ com:
1. Python reference implementation
2. Patch embedding especializado
3. Diferentes configuracoes de kernel/stride/padding

Zero external dependencies - uses only Python standard library.
"""

import sys
import os
import time
import random
import math

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from inference_pio.plugins.cpu.native_src import conv2d_wrapper as conv2d


def _gauss(mean=0.0, std=1.0):
    """Generate gaussian random number using Box-Muller transform."""
    u1 = random.random()
    u2 = random.random()
    if u1 < 1e-10:
        u1 = 1e-10
    z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
    return mean + std * z


def random_tensor_4d(shape, mean=0.0, std=1.0):
    """Generate random 4D tensor as nested lists."""
    N, C, H, W = shape
    return [[[[ _gauss(mean, std) for _ in range(W)] 
              for _ in range(H)] 
             for _ in range(C)] 
            for _ in range(N)]


def flatten_4d(tensor_4d):
    """Flatten 4D tensor to 1D list."""
    result = []
    for n in range(len(tensor_4d)):
        for c in range(len(tensor_4d[0])):
            for h in range(len(tensor_4d[0][0])):
                for w in range(len(tensor_4d[0][0][0])):
                    result.append(tensor_4d[n][c][h][w])
    return result


def median(values):
    """Calculate median of list."""
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 0:
        return (sorted_vals[mid-1] + sorted_vals[mid]) / 2
    return sorted_vals[mid]


def benchmark_conv2d(N, C_in, H, W, C_out, KH, KW, stride, padding, groups=1, name=""):
    """Benchmark Conv2d forward pass."""
    random.seed(42)

    # Create random input and weights (pure Python)
    input_4d = random_tensor_4d((N, C_in, H, W))
    weight_4d = random_tensor_4d((C_out, C_in // groups, KH, KW))
    bias_1d = [_gauss(0, 1) for _ in range(C_out)]

    # Flatten for C++ backend
    input_flat = flatten_4d(input_4d)
    weight_flat = flatten_4d(weight_4d)
    bias_flat = bias_1d

    # Warmup
    _ = conv2d.conv2d_forward(
        input_flat, weight_flat, bias_flat,
        N, C_in, H, W,
        C_out, KH, KW,
        stride, padding, groups
    )

    # Benchmark C++ backend
    iterations = 3
    cpp_times = []
    for _ in range(iterations):
        start = time.time()
        _ = conv2d.conv2d_forward(
            input_flat, weight_flat, bias_flat,
            N, C_in, H, W,
            C_out, KH, KW,
            stride, padding, groups
        )
        cpp_times.append(time.time() - start)

    cpp_time = median(cpp_times)

    # Calculate output shape
    H_out = (H + 2 * padding - KH) // stride + 1
    W_out = (W + 2 * padding - KW) // stride + 1
    output_size = N * C_out * H_out * W_out

    print(f"{name:40s} | "
          f"Input: {N}x{C_in}x{H}x{W} | "
          f"Kernel: {KH}x{KW} s={stride} p={padding} g={groups} | "
          f"C++: {cpp_time*1000:7.2f}ms | "
          f"Out: {N}x{C_out}x{H_out}x{W_out} ({output_size/1e6:.1f}M elems)")

    return cpp_time


def main():
    print("=" * 120)
    print("Conv2d C++ Backend Benchmark")
    print("=" * 120)
    print(f"Library: {conv2d.get_info()}")
    print("=" * 120)
    
    benchmarks = [
        # Vision Transformer Patch Embedding (SigLIP2)
        (1, 3, 336, 336, 1152, 14, 14, 14, 0, 1, "ViT Patch Embed (SigLIP2)"),
        
        # Standard Conv2d layers
        (1, 3, 224, 224, 64, 3, 3, 1, 1, 1, "Conv1: 3->64, 3x3 s1"),
        (1, 64, 112, 112, 128, 3, 3, 2, 1, 1, "Conv2: 64->128, 3x3 s2"),
        (1, 128, 56, 56, 256, 3, 3, 2, 1, 1, "Conv3: 128->256, 3x3 s2"),
        (1, 256, 28, 28, 512, 3, 3, 2, 1, 1, "Conv4: 256->512, 3x3 s2"),
        
        # Depthwise Conv2d (MobileNet style)
        (1, 128, 56, 56, 128, 3, 3, 1, 1, 128, "Depthwise: 128ch, 3x3"),
        (1, 256, 28, 28, 256, 3, 3, 1, 1, 256, "Depthwise: 256ch, 3x3"),
        
        # Pointwise Conv2d (1x1)
        (1, 64, 56, 56, 256, 1, 1, 1, 0, 1, "Pointwise: 64->256, 1x1"),
        (1, 256, 28, 28, 512, 1, 1, 1, 0, 1, "Pointwise: 256->512, 1x1"),
        
        # Grouped Conv2d
        (1, 64, 56, 56, 64, 3, 3, 1, 1, 4, "Grouped: 64ch, g=4"),
        (1, 128, 28, 28, 128, 3, 3, 1, 1, 8, "Grouped: 128ch, g=8"),
        
        # Large kernels
        (1, 3, 224, 224, 64, 7, 7, 2, 3, 1, "Large Kernel: 7x7 s2 p3"),
        (1, 64, 56, 56, 64, 5, 5, 1, 2, 1, "Medium Kernel: 5x5 s1 p2"),
    ]
    
    total_time = 0
    for benchmark in benchmarks:
        cpp_time = benchmark_conv2d(*benchmark)
        total_time += cpp_time
    
    print("=" * 120)
    print(f"Total time: {total_time*1000:.2f}ms")
    print("=" * 120)
    
    # Special benchmark for patch embedding comparison
    print("\n" + "=" * 120)
    print("Patch Embedding Special Case Comparison")
    print("=" * 120)
    
    N, C_in, H, W = 1, 3, 336, 336
    patch_size = 14
    C_out = 1152

    random.seed(42)
    input_4d = random_tensor_4d((N, C_in, H, W))
    weight_4d = random_tensor_4d((C_out, C_in, patch_size, patch_size))
    bias_1d = [_gauss(0, 1) for _ in range(C_out)]

    input_flat = flatten_4d(input_4d)
    weight_flat = flatten_4d(weight_4d)
    bias_flat = bias_1d

    # Generic conv2d
    _ = conv2d.conv2d_forward(
        input_flat, weight_flat, bias_flat,
        N, C_in, H, W,
        C_out, patch_size, patch_size,
        patch_size, 0, 1
    )

    iterations = 3
    generic_times = []
    for _ in range(iterations):
        start = time.time()
        _ = conv2d.conv2d_forward(
            input_flat, weight_flat, bias_flat,
            N, C_in, H, W,
            C_out, patch_size, patch_size,
            patch_size, 0, 1
        )
        generic_times.append(time.time() - start)

    # Specialized patch_embed
    _ = conv2d.conv2d_patch_embed(
        input_flat, weight_flat, bias_flat,
        N, C_in, H, W,
        patch_size, C_out
    )

    patch_times = []
    for _ in range(iterations):
        start = time.time()
        _ = conv2d.conv2d_patch_embed(
            input_flat, weight_flat, bias_flat,
            N, C_in, H, W,
            patch_size, C_out
        )
        patch_times.append(time.time() - start)

    generic_time = median(generic_times)
    patch_time = median(patch_times)

    print(f"Generic conv2d_forward:  {generic_time*1000:7.2f}ms")
    print(f"Specialized patch_embed: {patch_time*1000:7.2f}ms")
    print(f"Speedup: {generic_time/patch_time:.2f}x")
    print("=" * 120)


if __name__ == "__main__":
    main()
