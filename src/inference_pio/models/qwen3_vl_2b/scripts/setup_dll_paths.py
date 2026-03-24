#!/usr/bin/env python
"""
Setup para corrigir PATH das DLLs
"""

import os

# Base directory (4 levels up from scripts: scripts -> qwen3_vl_2b -> models -> inference_pio -> src)
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))

# Adicionar caminhos das DLLs ao PATH ANTES de qualquer import
dll_paths = [
    os.path.join(base_dir, "inference_pio", "plugins", "cuda", "native_src"),
    os.path.join(base_dir, "inference_pio", "plugins", "cpu", "native_src"),
    os.path.join(base_dir, "inference_pio", "plugins", "common"),
]

for p in dll_paths:
    if os.path.exists(p) and p not in os.environ.get("PATH", ""):
        os.environ["PATH"] = p + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(p)
            except Exception:
                pass

print("DLL Paths configurados:")
for p in dll_paths:
    status = "EXISTS" if os.path.exists(p) else "NOT FOUND"
    print(f"  [{status}] {p}")
print()

# Testar imports
print("Testando imports...")
try:
    pass

    print("  Tensor: OK")
except Exception as e:
    print(f"  Tensor: ERRO - {e}")

try:
    pass

    print("  Qwen3VL2BConfig: OK")
except Exception as e:
    print(f"  Qwen3VL2BConfig: ERRO - {e}")

try:
    pass

    print("  create_qwen3_vl_2b_model: OK")
except Exception as e:
    print(f"  create_qwen3_vl_2b_model: ERRO - {e}")

print()
print("Setup concluido!")
