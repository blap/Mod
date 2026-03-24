#!/usr/bin/env python3
"""Validação de Imports"""

import sys

print("=" * 60)
print("VALIDACAO DE IMPORTS")
print("=" * 60)

imports_to_test = [
    'inference_pio.plugins.common.errors',
    'inference_pio.plugins.opencl.opencl_backend',
    'inference_pio.plugins.opencl.opencl_kernels',
    'inference_pio.plugins.opencl.cl_structs',
]

valid = 0
invalid = 0

for module in imports_to_test:
    try:
        __import__(module)
        print(f"   [OK] {module}")
        valid += 1
    except Exception as e:
        print(f"    [FAIL] {module}: {str(e)[:60]}")
        invalid += 1

print()
print("=" * 60)
print(f"RESULTADO: {valid} OK, {invalid} FAIL")
print("=" * 60)
