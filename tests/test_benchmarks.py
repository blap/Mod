"""
Benchmark Suite - Tensor Operations Performance Tests

Tests performance of tensor operations using unittest framework.

Usage:
    python tests/test_benchmarks.py
"""
import sys
import os
import time
import unittest

sys.path.insert(0, os.path.abspath('src'))

from inference_pio.core.engine.backend import Tensor, HAS_CPU


class TestTensorBenchmarks(unittest.TestCase):
    """Benchmark tests for tensor operations."""

    @classmethod
    def setUpClass(cls):
        """Setup benchmark test suite."""
        print("=" * 80)
        print("BENCHMARK SUITE - Tensor Operations Performance")
        print("=" * 80)
        print()
        print(f"HAS_CPU: {HAS_CPU}")
        print()

    def _benchmark(self, name, func, iterations=10):
        """Run a benchmark test and print results."""
        # Warmup
        for _ in range(3):
            func()
        
        # Benchmark
        start = time.perf_counter()
        for _ in range(iterations):
            func()
        elapsed = time.perf_counter() - start
        
        avg_time = (elapsed * 1000) / iterations  # ms
        ops_per_sec = iterations / elapsed
        
        print(f"[BENCH] {name}:")
        print(f"  - Total time: {elapsed*1000:.2f} ms ({iterations} iterations)")
        print(f"  - Avg time: {avg_time:.3f} ms/op")
        print(f"  - Ops/sec: {ops_per_sec:.1f}")
        print()
        
        return avg_time

    def test_bench_tensor_creation(self):
        """Benchmark tensor creation."""
        def create_tensors():
            t = Tensor([64, 64], device='cpu')
            del t
        
        self._benchmark("Tensor Creation (64x64)", create_tensors, iterations=100)

    def test_bench_tensor_load(self):
        """Benchmark tensor load operation."""
        t = Tensor([128, 128], device='cpu')
        data = [1.0] * (128 * 128)
        
        def load_data():
            t.load(data)
        
        self._benchmark("Tensor Load (128x128)", load_data, iterations=50)

    def test_bench_tensor_fill(self):
        """Benchmark tensor fill operation."""
        t = Tensor([256, 256], device='cpu')
        
        def fill_tensor():
            t.fill(1.0)
        
        self._benchmark("Tensor Fill (256x256)", fill_tensor, iterations=50)

    def test_bench_tensor_add(self):
        """Benchmark tensor addition."""
        a = Tensor([128, 128], device='cpu')
        b = Tensor([128, 128], device='cpu')
        a.load([1.0] * (128 * 128))
        b.load([2.0] * (128 * 128))
        
        def add_tensors():
            _ = a.add(b)
        
        self._benchmark("Tensor Add (128x128)", add_tensors, iterations=50)

    def test_bench_tensor_multiply(self):
        """Benchmark element-wise multiplication."""
        a = Tensor([128, 128], device='cpu')
        b = Tensor([128, 128], device='cpu')
        a.load([1.0] * (128 * 128))
        b.load([2.0] * (128 * 128))
        
        def mul_tensors():
            _ = a.multiply(b)
        
        self._benchmark("Tensor Multiply (128x128)", mul_tensors, iterations=50)

    def test_bench_tensor_matmul(self):
        """Benchmark matrix multiplication."""
        a = Tensor([64, 64], device='cpu')
        b = Tensor([64, 64], device='cpu')
        a.load([1.0] * (64 * 64))
        b.load([2.0] * (64 * 64))
        
        def matmul_tensors():
            _ = a.matmul(b)
        
        self._benchmark("Tensor MatMul (64x64)", matmul_tensors, iterations=20)

    def test_bench_tensor_relu(self):
        """Benchmark ReLU activation."""
        t = Tensor([256, 256], device='cpu')
        t.load([float(i % 3 - 1) for i in range(256 * 256)])
        
        def relu_tensor():
            _ = t.relu()
        
        self._benchmark("Tensor ReLU (256x256)", relu_tensor, iterations=50)

    def test_bench_tensor_sigmoid(self):
        """Benchmark Sigmoid activation."""
        t = Tensor([256, 256], device='cpu')
        t.load([float(i % 10 - 5) for i in range(256 * 256)])
        
        def sigmoid_tensor():
            _ = t.sigmoid()
        
        self._benchmark("Tensor Sigmoid (256x256)", sigmoid_tensor, iterations=50)

    def test_bench_tensor_softmax(self):
        """Benchmark Softmax activation."""
        t = Tensor([1, 1000], device='cpu')
        t.load([float(i) for i in range(1000)])
        
        def softmax_tensor():
            _ = t.softmax()
        
        self._benchmark("Tensor Softmax (1x1000)", softmax_tensor, iterations=30)

    def test_bench_tensor_rms_norm(self):
        """Benchmark RMSNorm operation."""
        t = Tensor([64, 128], device='cpu')
        w = Tensor([128], device='cpu')
        t.load([float(i % 10) for i in range(64 * 128)])
        w.load([1.0] * 128)
        
        def rmsnorm_tensor():
            _ = t.rms_norm(w)
        
        self._benchmark("Tensor RMSNorm (64x128)", rmsnorm_tensor, iterations=30)

    def test_bench_tensor_argmax(self):
        """Benchmark Argmax operation."""
        t = Tensor([1000], device='cpu')
        t.load([float(i) for i in range(1000)])
        
        def argmax_tensor():
            _ = t.argmax()
        
        self._benchmark("Tensor Argmax (1000)", argmax_tensor, iterations=100)

    def test_bench_tensor_transpose(self):
        """Benchmark Transpose operation."""
        t = Tensor([128, 256], device='cpu')
        t.load([float(i) for i in range(128 * 256)])
        
        def transpose_tensor():
            _ = t.transpose()
        
        self._benchmark("Tensor Transpose (128x256)", transpose_tensor, iterations=50)

    def test_bench_tensor_scale(self):
        """Benchmark scalar multiplication."""
        t = Tensor([256, 256], device='cpu')
        t.load([1.0] * (256 * 256))
        
        def scale_tensor():
            _ = t.scale(2.0)
        
        self._benchmark("Tensor Scale (256x256)", scale_tensor, iterations=50)

    def test_bench_tensor_silu(self):
        """Benchmark SiLU activation."""
        t = Tensor([256, 256], device='cpu')
        t.load([float(i % 10 - 5) for i in range(256 * 256)])
        
        def silu_tensor():
            _ = t.silu()
        
        self._benchmark("Tensor SiLU (256x256)", silu_tensor, iterations=50)

    def test_bench_tensor_gelu(self):
        """Benchmark GELU activation."""
        t = Tensor([256, 256], device='cpu')
        t.load([float(i % 10 - 5) for i in range(256 * 256)])
        
        def gelu_tensor():
            _ = t.gelu()
        
        self._benchmark("Tensor GELU (256x256)", gelu_tensor, iterations=50)


def run_benchmarks():
    """Run all benchmark tests."""
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestTensorBenchmarks)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print()
    print("=" * 80)
    print(f"BENCHMARK COMPLETE: {result.testsRun} tests")
    print("=" * 80)

    return len(result.failures) == 0 and len(result.errors) == 0


if __name__ == '__main__':
    success = run_benchmarks()
    sys.exit(0 if success else 1)
