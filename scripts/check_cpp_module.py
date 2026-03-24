#!/usr/bin/env python
"""Checksr estrutura do modulo C++"""

import os
import sys

print("Python:", sys.version)
print()

# Checksr se DLL existe
dll_path = "src/inference_pio/plugins/cpu/native_src/libpatch_embed.dll"
print(f"DLL existe: {os.path.exists(dll_path)}")
if os.path.exists(dll_path):
    print(f"DLL tamanho: {os.path.getsize(dll_path)} bytes")
print()

# Checksr wrapper
wrapper_path = "src/inference_pio/plugins/cpu/native_src/patch_embed_wrapper.py"
print(f"Wrapper existe: {os.path.exists(wrapper_path)}")
print()

# Listar arquivos no diretorio
print("Arquivos no native_src:")
native_src_dir = "src/inference_pio/plugins/cpu/native_src"
for f in os.listdir(native_src_dir):
    if f.endswith(".py") or f.endswith(".dll"):
        filepath = os.path.join(native_src_dir, f)
        size = os.path.getsize(filepath)
        print(f"  {f} ({size} bytes)")

print()
print("Tentando importar patch_embed_wrapper...")
try:
    from inference_pio.plugins.cpu.native_src import patch_embed_wrapper as cpp
    print("  SUCESSO!")
    print(f"  DLL: {cpp._get_library()}")
except Exception as e:
    print(f"  ERRO: {e}")
