#!/usr/bin/env python3
"""
Teste simples para verificar pipeline heterogêneo.
"""

from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator
import logging
import os
import sys

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

MODEL_PATH = os.environ.get("QWEN_MODEL_PATH", "H:/Qwen3-VL-2B-Instruct")


print("=" * 70)
print("TESTE PIPELINE HETEROGENEO")
print("=" * 70)

print(f"\nModel path: {MODEL_PATH}")
print("Device: auto (deve detectar GPU)")
print("=" * 70)

try:
    generator = Qwen3VLGenerator(model_path=MODEL_PATH, device="auto", max_new_tokens=5)

    print("\n" + "=" * 70)
    print("STATUS DO GENERATOR")
    print("=" * 70)
    print(f"Device: {generator.device}")
    print(f"use_heterogeneous: {generator.use_heterogeneous}")

    if hasattr(generator, "heterogeneous_config"):
        config = generator.heterogeneous_config
        print("\nHETEROGENEOUS CONFIG:")
        print(f"  total_layers: {config['total_layers']}")
        print(f"  gpu_start: {config['gpu_start']}")
        print(f"  gpu_end: {config['gpu_end']}")
        print(f"  gpu_layers: {config['gpu_layers']}")
        print(f"  cpu_layers_before: {config['cpu_layers_before']}")
        print(f"  cpu_layers_after: {config['cpu_layers_after']}")
    else:
        print("\nheterogeneous_config: NAO DISPONIVEL")

    print(f"\nModel type: {generator.model.get('type', 'unknown')}")

    if generator.model.get("type") == "heterogeneous":
        print("OK PIPELINE HETEROGENEO ATIVO!")
    else:
        print("✗ USANDO CPU-ONLY (fallback)")

    print("=" * 70)

except Exception as e:
    print(f"\n[ERRO] {e}")
    import traceback

    traceback.print_exc()
    sys.exit(1)
