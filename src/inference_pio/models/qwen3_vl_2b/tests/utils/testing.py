# ============================================================================
# TESTING UTILITIES - Shared Test Fixtures and Utilities for unittest
# ============================================================================
"""
Shared test fixtures and utilities for Qwen3-VL-2B tests.

Converted from pytest to unittest (Python stdlib).
All fixtures are now helper functions or class methods.

Usage:
    from inference_pio.models.qwen3_vl_2b.tests.utils.testing import (
        BaseTestCase,
        ModelTestCase,
        backend_config,
    )

    class MyTest(BaseTestCase):
        def setUp(self):
            super().setUp()
            self.backend_config = backend_config()
"""

import functools
import random
import unittest
from threading import Thread
from typing import Any, Callable, Dict, List, Optional

# Import constants for convenience in tests
# Use absolute import to avoid relative import issues
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from constants import (
    BENCHMARK_ITERATIONS,
    BENCHMARK_TIMEOUT,
    BENCHMARK_WARMUP,
    EXPECTED_NUM_TENSORS,
)

# ============================================================================
# TIMEOUT UTILITIES
# ============================================================================

# Default timeout: 2 minutes (120 seconds) per test
# This applies to all tests unless overridden by specific timeout decorators
DEFAULT_TEST_TIMEOUT = 120  # seconds


class TimeoutError(Exception):
    """Exception raised when a test times out."""


def timeout(seconds: int):
    """
    Decorator to add timeout to test methods.

    Usage:
        @timeout(1200)  # 20 minutes timeout
        def test_long_running(self):
            ...

    Note: On Unix systems, signal.alarm() is used for precise timing.
    On Windows, a thread-based approach is used.
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            result = [None]
            exception = [None]

            def target():
                try:
                    result[0] = func(*args, **kwargs)
                except Exception as e:
                    exception[0] = e

            thread = Thread(target=target)
            thread.daemon = True
            thread.start()
            thread.join(timeout=seconds)

            if thread.is_alive():
                raise TimeoutError(f"Test timed out after {seconds} seconds")
            if exception[0]:
                raise exception[0]

            return result[0]

        return wrapper

    return decorator


# Default timeouts for different test categories
TIMEOUT_UNIT = 60  # 1 minute for unit tests
TIMEOUT_INTEGRATION = 300  # 5 minutes for integration tests
TIMEOUT_MODEL_LOADING = 1200  # 20 minutes for model loading tests
TIMEOUT_MULTIMODAL = 600  # 10 minutes for multimodal tests
TIMEOUT_DEFAULT = DEFAULT_TEST_TIMEOUT  # 2 minutes default


# ============================================================================
# HELPER FUNCTIONS (replacing pytest fixtures)
# ============================================================================


def backend_config() -> Dict[str, Any]:
    """
    Backend configuration helper function.

    Returns:
        Dict with default backend configuration
    """
    return {
        "name": "cpu",
        "device": "cpu",
        "description": "CPU (AVX2 optimized)",
        "requires_cuda": False,
        "requires_opencl": False,
        "use_optimized": False,
    }


def backend_configs() -> List[Dict[str, Any]]:
    """
    Multiple backend configurations for parameterized tests.

    Returns:
        List of backend configuration dicts
    """
    return [
        {"name": "cpu", "device": "cpu", "description": "CPU (AVX2 optimized)"},
        {"name": "cuda", "device": "cuda", "description": "CUDA", "requires_cuda": True},
        {"name": "opencl", "device": "opencl", "description": "OpenCL", "requires_opencl": True},
        {
            "name": "optimized",
            "device": "cuda",
            "description": "Optimized (CUDA async)",
            "requires_cuda": True,
            "use_optimized": True,
        },
    ]


def random_float_list(size: int, min_val: float = 0.0, max_val: float = 1.0) -> List[float]:
    """
    Generate a list of random floats.

    Args:
        size: Number of floats to generate
        min_val: Minimum value (default: 0.0)
        max_val: Maximum value (default: 1.0)

    Returns:
        List of random floats
    """
    return [random.uniform(min_val, max_val) for _ in range(size)]


def random_int_list(size: int, min_val: int = 0, max_val: int = 100) -> List[int]:
    """
    Generate a list of random integers.

    Args:
        size: Number of integers to generate
        min_val: Minimum value (default: 0)
        max_val: Maximum value (default: 100)

    Returns:
        List of random integers
    """
    return [random.randint(min_val, max_val) for _ in range(size)]


# ============================================================================
# BASE TEST CASES (replacing pytest fixtures with unittest base classes)
# ============================================================================


class BaseTestCase(unittest.TestCase):
    """
    Base test case with common setup/teardown for all tests.

    Provides:
    - Common test utilities
    - Backend configuration helpers
    - Test tensor creation helpers
    """

    def setUp(self) -> None:
        """Set up common test fixtures."""
        self._backend_config = backend_config()
        self._backend_configs = backend_configs()

    def tearDown(self) -> None:
        """Clean up after tests."""
        self._backend_config = None
        self._backend_configs = None

    def create_test_tensor(self, shape: List[int], value: float = 1.0) -> Any:
        """
        Create a test tensor with given shape and value.

        Args:
            shape: Tensor shape as list of ints
            value: Value to fill tensor with (default: 1.0)

        Returns:
            Tensor object from backend
        """
        from inference_pio.core.engine.backend import Tensor

        tensor = Tensor(shape)
        total_size = 1
        for dim in shape:
            total_size *= dim
        tensor.load([value] * total_size)
        return tensor

    def get_backend_config(self, name: str = "cpu") -> Dict[str, Any]:
        """
        Get backend configuration by name.

        Args:
            name: Backend name ('cpu', 'cuda', 'opencl', 'optimized')

        Returns:
            Backend configuration dict
        """
        for config in self._backend_configs:
            if config["name"] == name:
                return config
        return self._backend_config


class ModelTestCase(BaseTestCase):
    """
    Base test case for model-specific tests.

    Extends BaseTestCase with model-specific helpers.
    """

    def setUp(self) -> None:
        """Set up model test fixtures."""
        super().setUp()
        self._model = None

    def tearDown(self) -> None:
        """Clean up model after tests."""
        if self._model is not None:
            self._model = None
        super().tearDown()

    def create_test_config(
        self,
        vocab_size: int = 1000,
        hidden_size: int = 256,
        num_hidden_layers: int = 2,
        num_attention_heads: int = 4,
        num_key_value_heads: int = 2,
        head_dim: int = 64,
        intermediate_size: int = 512,
    ) -> Any:
        """
        Create a test configuration for Qwen3VL2BModel.

        Args:
            vocab_size: Vocabulary size
            hidden_size: Hidden dimension
            num_hidden_layers: Number of transformer layers
            num_attention_heads: Number of attention heads
            num_key_value_heads: Number of KV heads for GQA
            head_dim: Head dimension
            intermediate_size: MLP intermediate dimension

        Returns:
            Qwen3VL2BConfig instance
        """
        from inference_pio.models.qwen3_vl_2b.config import (
            Qwen3VL2BConfig,
            Qwen3VLMergerConfig,
            Qwen3VLTextConfig,
            Qwen3VLVisionConfig,
        )

        text_config = Qwen3VLTextConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            intermediate_size=intermediate_size,
        )
        vision_config = Qwen3VLVisionConfig()
        merger_config = Qwen3VLMergerConfig()

        return Qwen3VL2BConfig(
            text_config=text_config,
            vision_config=vision_config,
            merger_config=merger_config,
        )


class BenchmarkTestCase(BaseTestCase):
    """
    Base test case for benchmark/performance tests.

    Provides timing utilities and benchmark configuration.
    """

    def setUp(self) -> None:
        """Set up benchmark test fixtures."""
        super().setUp()
        self._warmup_iterations = BENCHMARK_WARMUP
        self._benchmark_iterations = BENCHMARK_ITERATIONS
        self._benchmark_timeout = BENCHMARK_TIMEOUT
        self._results: Dict[str, float] = {}

    def tearDown(self) -> None:
        """Clean up benchmark results."""
        self._results = {}
        super().tearDown()

    def record_benchmark(self, name: str, value: float) -> None:
        """
        Record a benchmark result.

        Args:
            name: Benchmark name
            value: Benchmark value (e.g., time in seconds)
        """
        self._results[name] = value

    def get_benchmark(self, name: str) -> Optional[float]:
        """
        Get a recorded benchmark result.

        Args:
            name: Benchmark name

        Returns:
            Benchmark value or None if not found
        """
        return self._results.get(name)


class PerformanceTestCase(BenchmarkTestCase):
    """
    Base test case for performance tests with additional utilities.

    Extends BenchmarkTestCase with performance-specific helpers.
    """

    def setUp(self) -> None:
        """Set up performance test fixtures."""
        super().setUp()
        self._memory_before: float = 0.0
        self._memory_after: float = 0.0

    def tearDown(self) -> None:
        """Clean up performance test fixtures."""
        self._memory_before = 0.0
        self._memory_after = 0.0
        super().tearDown()

    def measure_memory(self) -> float:
        """
        Measure current memory usage in MB.

        Returns:
            Memory usage in MB
        """
        import gc
        import sys

        gc.collect()

        # Usar resource em todas as plataformas
        try:
            import resource
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        except Exception:
            return 0.0

    def start_memory_tracking(self) -> None:
        """Start memory tracking."""
        self._memory_before = self.measure_memory()

    def end_memory_tracking(self) -> float:
        """
        End memory tracking and return delta.

        Returns:
            Memory delta in MB
        """
        self._memory_after = self.measure_memory()
        return self._memory_after - self._memory_before


# ============================================================================
# MODULE EXPORTS
# ============================================================================

__all__ = [
    # Constants
    "EXPECTED_NUM_TENSORS",
    "BENCHMARK_ITERATIONS",
    "BENCHMARK_WARMUP",
    "BENCHMARK_TIMEOUT",
    # Timeout utilities
    "TimeoutError",
    "timeout",
    "DEFAULT_TEST_TIMEOUT",
    "TIMEOUT_UNIT",
    "TIMEOUT_INTEGRATION",
    "TIMEOUT_MODEL_LOADING",
    "TIMEOUT_MULTIMODAL",
    "TIMEOUT_DEFAULT",
    # Helper functions
    "backend_config",
    "backend_configs",
    "random_float_list",
    "random_int_list",
    # Base test case classes
    "BaseTestCase",
    "ModelTestCase",
    "BenchmarkTestCase",
    "PerformanceTestCase",
]
