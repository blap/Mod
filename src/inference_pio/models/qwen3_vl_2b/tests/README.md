# Qwen3-VL-2B Test Suite

This document describes the test suite structure, how to run tests, and guidelines for adding new tests.

## Directory Structure

```
tests/
├── test_config.py               # Configuration validation tests
├── test_cpp_tensor_ops.py       # C++ tensor operations tests
├── test_cpp_loaders.py          # C++ loader tests
├── test_cuda_kernels.py         # CUDA kernel tests
├── test_layers.py               # Layer tests
├── test_optimizations.py        # Optimization tests
├── test_plugin.py               # Plugin tests
├── test_phase_cpp.py            # C++ optimization tests
├── test_edge_cases.py           # Edge case tests
├── test_backend.py              # Backend integration tests
├── test_inference_pipeline.py   # Inference pipeline tests
├── test_integration_basic.py    # Basic integration tests
├── test_multimodal.py           # Multimodal component tests (unit)
├── test_multimodal_integration.py # Multimodal integration tests
├── test_official_inference.py   # Official inference benchmark
├── test_performance.py          # Performance tests (latency + throughput)
├── test_generator.py            # Generator component tests (NEW)
├── test_full_model_inference.py # Full model inference tests (consolidated)
├── test_vision_encoder.py       # Vision encoder tests
├── test_integrated_features.py  # Integrated features tests
├── test_real_inference.py       # Real inference tests
├── test_backend_fixes.py        # Backend fix tests
├── test_cuda_availability.py    # CUDA availability tests
├── test_cuda_performance.py     # CUDA performance tests
├── test_memory.py               # Memory tests
├── test_performance_improvements.py # Performance tracking
├── test_simplified_model.py     # Simplified model tests
├── test_qwen3_vl_encoder.py     # Qwen3 VL encoder tests
├── conftest.py                  # Shared fixtures
├── constants.py                 # Test constants
├── run_tests.py                 # Test runner script
├── CONTRIBUTING.md              # Contribution guidelines
└── README.md                    # This file
```

## Running Tests

### Run All Tests

```bash
cd src/inference_pio/models/qwen3_vl_2b/tests
python -m unittest discover -v
```

### Run Single Test File

```bash
python -m unittest test_config.py -v
python -m unittest test_generator.py -v
python -m unittest test_multimodal.py -v
python -m unittest test_performance.py -v
```

### Run Single Test Class

```bash
python -m unittest test_generator.TestContinuousBatchGenerator -v
```

### Run Single Test Method

```bash
python -m unittest test_generator.TestContinuousBatchGenerator.test_add_request -v
```

### Run with Coverage

```bash
coverage run -m unittest discover -s tests
coverage report
coverage html
```

## Test Categories

### Unit Tests

- **Purpose**: Test individual components in isolation
- **Duration**: < 1 second per test
- **Dependencies**: Minimal, no external resources
- **Examples**: Config validation, tensor operations, utility functions, generator components

### Integration Tests

- **Purpose**: Test component interactions
- **Duration**: < 10 seconds per test
- **Dependencies**: May require model loading
- **Examples**: Backend integration, inference pipeline, multimodal tests

### Performance Tests

- **Purpose**: Measure and track performance metrics
- **Duration**: Variable (may be longer)
- **Dependencies**: May require GPU/CUDA
- **Examples**: Latency, throughput, memory benchmarks

## Naming Conventions

### Test Files

- All test files: `test_*.py`
- Unit tests for components: `test_<component>.py`
- Integration tests: `test_<component>_integration.py`

### Test Classes

- Use `Test` prefix followed by component name
- Example: `TestContinuousBatchGenerator`, `TestMultimodalIntegration`

### Test Methods

- Use `test_` prefix followed by descriptive name
- Use snake_case for method names
- Example: `test_add_request`, `test_forward_pass`, `test_batch_size_zero`

## Test Files Reference

### Core Component Tests

| File | Description |
|------|-------------|
| `test_config.py` | Configuration validation |
| `test_vision_encoder.py` | SigLIP2 Vision Encoder tests |
| `test_generator.py` | ContinuousBatchGenerator, TokenCacheManager |
| `test_layers.py` | Transformer layer tests |
| `test_backend.py` | Backend integration |

### Integration Tests

| File | Description |
|------|-------------|
| `test_multimodal.py` | Vision encoder + merger + LLM integration |
| `test_multimodal_integration.py` | Real multimodal inference tests |
| `test_inference_pipeline.py` | Full inference pipeline |
| `test_full_model_inference.py` | Full model (28L) with all optimizations |
| `test_integrated_features.py` | Fused kernels, KV cache, speculative decoding |

### Performance Tests

| File | Description |
|------|-------------|
| `test_performance.py` | Latency and throughput benchmarks |
| `test_memory.py` | Memory usage benchmarks |
| `test_cuda_performance.py` | CUDA-specific performance |

### C++/CUDA Tests

| File | Description |
|------|-------------|
| `test_cpp_tensor_ops.py` | C++ tensor operations |
| `test_cpp_loaders.py` | C++ loader tests |
| `test_cuda_kernels.py` | CUDA kernel tests |
| `test_phase_cpp.py` | Phase 4 & 5 C++ optimizations |

## Adding New Tests

### 1. Choose the Right Category

- **Unit test**: Testing a single function/class in isolation
- **Integration test**: Testing multiple components working together
- **Performance test**: Measuring performance metrics

### 2. Follow the Template

```python
"""
Test Module Description

Brief description of what this module tests.

Usage:
    python -m unittest tests/test_module.py -v
"""

import unittest


class TestComponentName(unittest.TestCase):
    """Tests for ComponentName."""

    def setUp(self):
        """Set up test fixtures."""
        pass

    def tearDown(self):
        """Clean up after tests."""
        pass

    def test_feature_basic(self):
        """Test basic feature."""
        # Arrange
        # Act
        # Assert
        self.assertTrue(...)


if __name__ == "__main__":
    unittest.main(verbosity=2)
```

### 3. Use Appropriate Assertions

```python
# Equality
self.assertEqual(a, b)
self.assertNotEqual(a, b)

# Boolean
self.assertTrue(x)
self.assertFalse(x)

# None
self.assertIsNone(x)
self.assertIsNotNone(x)

# Exceptions
with self.assertRaises(ValueError):
    raise ValueError("expected")

# Approximate equality (floats)
self.assertAlmostEqual(a, b, places=5)
```

### 4. Add Docstrings

Every test method should have a docstring explaining:
- What is being tested
- Expected behavior
- Any special conditions

## Timeouts

Tests have default timeouts based on category:

| Category | Default Timeout |
|----------|----------------|
| Unit tests | 60 seconds |
| Integration tests | 300 seconds (5 min) |
| Model loading | 1200 seconds (20 min) |
| Multimodal tests | 600 seconds (10 min) |

## Skipping Tests

Skip tests conditionally:

```python
import unittest

class TestOptionalFeature(unittest.TestCase):

    @unittest.skipUnless(HAS_CUDA, "CUDA not available")
    def test_cuda_feature(self):
        """Test CUDA-specific feature."""
        pass

    @unittest.skip("Feature not yet implemented")
    def test_future_feature(self):
        """Test future feature."""
        pass
```

## Test Resources

Place test resources (images, data files) in `tests/resources/`:

```
tests/
└── resources/
    ├── test_image.jpg
    ├── test_data.json
    └── fixtures/
        └── ...
```

## Continuous Integration

Tests are run automatically on:
- Pull requests
- Main branch commits
- Scheduled nightly runs

## Coverage Goals

- **Minimum coverage**: 90%
- **Critical paths**: 100% (model forward, weight loading, tokenization)

Generate coverage report:

```bash
coverage run -m unittest discover
coverage report --fail-under=90
```

## Consolidated Tests

The following tests have been consolidated to reduce duplication:

| Original Files | Consolidated To | Reason |
|----------------|-----------------|--------|
| `test_latency.py`, `test_throughput.py` | `test_performance.py` | Unified performance testing |
| `test_multimodal_inference.py`, `test_multimodal_real.py` | `test_multimodal_integration.py` | Unified multimodal integration |
| `test_full_model_28l.py`, `test_full_model_pipeline.py`, `test_full_pipeline_with_all_optimizations.py` | `test_full_model_inference.py` | Unified full model testing |

## Deleted Tests

| File | Reason |
|------|--------|
| `test_flash_attention_benchmark.py` | Obsolete - Flash Attention benchmark moved to benchmarks/ |

## Troubleshooting

### Test Hangs

If a test hangs:
1. Check for infinite loops
2. Verify CUDA context initialization
3. Ensure proper cleanup in `tearDown()`

### Memory Issues

If tests fail with memory errors:
1. Reduce batch sizes
2. Use smaller test configurations
3. Call `gc.collect()` between tests

### CUDA Errors

For CUDA-related failures:
1. Check GPU availability with `nvidia-smi`
2. Verify CUDA version compatibility
3. Use `@unittest.skipUnless(HAS_CUDA, ...)` for CUDA tests

### C++ Library Errors

For C++ library loading failures:
1. Run `build_cpp.bat` to compile required libraries
2. Ensure Visual C++ Redistributable is installed
3. Check that DLLs are in the correct path

## Test Results

Test results are stored in the `test_results/` directory:

| File | Description |
|------|-------------|
| `VALIDACAO_SUITE_COMPLETA.md` | Complete validation report with detailed analysis |
| `RESUMO_EXECUTIVO.md` | Executive summary with metrics and action items |
| `COMPLETE_SUITE_RESULTS.txt` | Raw test output |

### Latest Results Summary (2026-03-02)

| Metric | Value | Status |
|--------|-------|--------|
| **Total Tests** | 234 | ✅ |
| **Pass Rate** | 74.8% (175/234) | ⚠️ Below 90% target |
| **Errors** | 31 (13.2%) | ❌ Above 5% target |
| **Skipped** | 6 (2.6%) | ✅ Within target |
| **Execution Time** | 9.2 minutes | ✅ Within target |

#### Status by Component

| Component | Tests | Pass | Error | Skip | Status |
|-----------|-------|------|-------|------|--------|
| Config | 5 | 5 | 0 | 0 | ✅ |
| C++ Tensor Ops | 14 | 14 | 0 | 0 | ✅ |
| Backend | 3 | 2 | 0 | 1 | ✅ |
| C++ Loaders | 23 | 6 | 17 | 0 | ❌ |
| CUDA Tests | 10 | 0 | 4 | 6 | ⚠️ |
| Edge Cases | 23 | 19 | 4 | 0 | ⚠️ |
| Full Model | 5 | 5 | 0 | 0 | ✅ |
| Generator | 28 | 27 | 1 | 0 | ✅ |
| Integration | 28 | 28 | 0 | 0 | ✅ |
| Phase C++ | 20 | 20 | 0 | 0 | ✅ |
| Real Inference | 35 | 35 | 0 | 2 | ✅ |

See `test_results/VALIDACAO_SUITE_COMPLETA.md` for detailed analysis and recommendations.

## Known Issues

### High Priority

| Issue | Affected Tests | Root Cause | Workaround |
|-------|----------------|------------|------------|
| C++ libraries not compiled | 21 tests in test_cpp_loaders.py | libtensor_ops.dll missing | Run `build_cpp.bat` |
| CUDA not available | 6 tests | No NVIDIA GPU | Tests skipped automatically |
| Empty input handling | 4 tests in test_edge_cases.py | Model doesn't handle zero-size inputs | Fix in progress |

### Medium Priority

| Issue | Affected Tests | Root Cause | Workaround |
|-------|----------------|------------|------------|
| Flash Attention library missing | 2 tests | C++ library not compiled | Use Python fallback |
| test_generate_all failing | 1 test | Feature in development | Skip until complete |
| test_early_exit_config failing | 1 test | Feature in development | Skip until complete |

## Next Steps

### Immediate (This Week)
- [ ] Compile C++ libraries (`build_cpp.bat`)
- [ ] Add skip decorators for CUDA tests
- [ ] Fix empty input handling in model

### Short Term (2 Weeks)
- [ ] Compile Flash Attention library
- [ ] Complete in-development features
- [ ] Achieve 90%+ pass rate

### Long Term (1 Month)
- [ ] Set up CI/CD pipeline
- [ ] Add automated performance tracking
- [ ] Document hardware requirements per test

## Contact

For questions about the test suite:
- Open an issue on GitHub
- Contact the maintainers

---

*Last updated: March 2, 2026*  
*Next review: March 9, 2026*
