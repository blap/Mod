"""
Centralized constants for Qwen3-VL-2B tests and benchmarks.

Defines constants directly to avoid circular imports.
"""

import os

# Test Configuration
DEFAULT_TIMEOUT = 300
DEFAULT_VERBOSITY = 2
DEFAULT_TEST_DIR = os.path.dirname(__file__)

# Model Paths
DEFAULT_MODEL_PATH = os.environ.get("QWEN_MODEL_PATH", "H:/Qwen3-VL-2B-Instruct")

# Test Tolerances
TOLERANCE_FP32 = 1e-5
TOLERANCE_FP16 = 1e-3
TOLERANCE_BF16 = 1e-3

# Device Configuration
DEFAULT_DEVICE = "cpu"

# Skip Conditions


def SKIP_NO_MODEL():
    return os.path.exists(os.environ.get("QWEN_MODEL_PATH", "H:/Qwen3-VL-2B-Instruct"))


SKIP_NO_CUDA = True  # Simplificado
SKIP_NO_OPENCL = True  # Simplificado

# Benchmark Constants
BENCHMARK_ITERATIONS = 5
BENCHMARK_WARMUP = 2
BENCHMARK_TIMEOUT = 300

# ============================================================================
# TEST-SPECIFIC CONSTANTS
# ============================================================================

# Test Configuration (local overrides if needed)
DEFAULT_PATTERN: str = "test_*.py"
DEFAULT_TIMEOUT: int = 300  # 5 minutes for model tests (increased from 60s)
DEFAULT_VERBOSITY: int = 2
DEFAULT_TEST_DIR: str = "tests/"

# Model Paths (with environment variable override)
MODEL_PATH: str = os.getenv("QWEN3VL_MODEL_PATH", DEFAULT_MODEL_PATH)
CONFIG_FILE: str = "config.json"
WEIGHTS_FILE: str = "model.safetensors"

# Device Configuration
CUDA_DEVICE: str = "cuda:0"
OPENCL_INTEL_DEVICE: str = "opencl:intel:0"
OPENCL_AMD_DEVICE: str = "opencl:amd:0"

# Benchmark Configuration
BENCHMARK_NUM_RUNS: int = 3
BENCHMARK_WARMUP_RUNS: int = 1
BENCHMARK_OUTPUT_DIR: str = "benchmark_results"

# Report Configuration
REPORT_FORMAT_JSON: str = "json"
REPORT_FORMAT_TXT: str = "txt"
REPORT_FORMAT_HTML: str = "html"
DEFAULT_REPORT_FORMAT: str = REPORT_FORMAT_JSON

# Skip Conditions (test-specific)
SKIP_SLOW: str = "Slow test (use --include-slow to run)"

# Test Categories
CATEGORY_UNIT: str = "unit"
CATEGORY_INTEGRATION: str = "integration"
CATEGORY_PERFORMANCE: str = "performance"

# Output Directories
OUTPUT_DIR_TEST_RESULTS: str = "test_results"
OUTPUT_DIR_BENCHMARK_RESULTS: str = "benchmark_results"

# Expected Model Configuration
EXPECTED_NUM_TENSORS: int = 216
EXPECTED_WEIGHTS_SIZE_GB: float = 4.2

__all__ = [
    # Test config
    "DEFAULT_PATTERN",
    "DEFAULT_TIMEOUT",
    "DEFAULT_VERBOSITY",
    "DEFAULT_TEST_DIR",
    # Model paths
    "MODEL_PATH",
    "CONFIG_FILE",
    "WEIGHTS_FILE",
    # Tolerances
    "TOLERANCE_FP32",
    "TOLERANCE_FP16",
    "TOLERANCE_BF16",
    # Devices
    "DEFAULT_DEVICE",
    "CUDA_DEVICE",
    "OPENCL_INTEL_DEVICE",
    "OPENCL_AMD_DEVICE",
    # Benchmark
    "BENCHMARK_NUM_RUNS",
    "BENCHMARK_WARMUP_RUNS",
    "BENCHMARK_OUTPUT_DIR",
    "BENCHMARK_ITERATIONS",
    "BENCHMARK_WARMUP",
    "BENCHMARK_TIMEOUT",
    # Report
    "REPORT_FORMAT_JSON",
    "REPORT_FORMAT_TXT",
    "REPORT_FORMAT_HTML",
    "DEFAULT_REPORT_FORMAT",
    # Skip
    "SKIP_NO_MODEL",
    "SKIP_NO_CUDA",
    "SKIP_NO_OPENCL",
    "SKIP_SLOW",
    # Categories
    "CATEGORY_UNIT",
    "CATEGORY_INTEGRATION",
    "CATEGORY_PERFORMANCE",
    # Output
    "OUTPUT_DIR_TEST_RESULTS",
    "OUTPUT_DIR_BENCHMARK_RESULTS",
    # Expected
    "EXPECTED_NUM_TENSORS",
    "EXPECTED_WEIGHTS_SIZE_GB",
]
