#!/usr/bin/env python
"""
Run All Tests Summary

Executes all available tests and provides a summary report.
"""

import sys
import os
import unittest
import time

sys.path.insert(0, 'src')

# Test modules to run
TEST_MODULES = [
    'inference_pio.models.qwen3_vl_2b.tests.unit.test_config',
    'inference_pio.models.qwen3_vl_2b.tests.unit.test_layers',
    'inference_pio.models.qwen3_vl_2b.tests.unit.test_plugin',
    'inference_pio.models.qwen3_vl_2b.tests.unit.test_cpp_tensor_ops',
    'inference_pio.models.qwen3_vl_2b.tests.integration.test_backend',
    'inference_pio.models.qwen3_vl_2b.tests.integration.test_integration_basic',
    'inference_pio.models.qwen3_vl_2b.tests.integration.test_multimodal',
    'inference_pio.models.qwen3_vl_2b.tests.integration.test_inference_pipeline',
    'inference_pio.models.qwen3_vl_2b.tests.integration.test_multimodal_real.TestVisionLanguageMergerReal',
    'inference_pio.models.qwen3_vl_2b.tests.integration.test_multimodal_real.TestMultimodalForwardReal',
]

def run_all_tests():
    """Run all tests and return results."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    for module_name in TEST_MODULES:
        try:
            module = __import__(module_name, fromlist=[''])
            tests = loader.loadTestsFromModule(module)
            suite.addTests(tests)
            print(f"Loaded: {module_name}")
        except Exception as e:
            print(f"Failed to load {module_name}: {e}")
    
    runner = unittest.TextTestRunner(verbosity=2)
    start_time = time.time()
    result = runner.run(suite)
    elapsed = time.time() - start_time
    
    return result, elapsed

if __name__ == '__main__':
    print("=" * 70)
    print("RUNNING ALL TESTS")
    print("=" * 70)
    
    result, elapsed = run_all_tests()
    
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    print(f"Total tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Skipped: {len(result.skipped)}")
    print(f"Total time: {elapsed:.2f}s")
    print("=" * 70)
    
    if result.failures:
        print("\nFAILURES:")
        for test, traceback in result.failures:
            print(f"  - {test}: {traceback[:200]}...")
    
    if result.errors:
        print("\nERRORS:")
        for test, traceback in result.errors:
            print(f"  - {test}: {traceback[:200]}...")
    
    if result.skipped:
        print("\nSKIPPED:")
        for test, reason in result.skipped:
            print(f"  - {test}: {reason}")
    
    sys.exit(0 if result.wasSuccessful() else 1)
