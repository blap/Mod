#!/usr/bin/env python3
"""Test script para carregar todas as 11 DLLs necessárias."""

import ctypes
import os
from pathlib import Path

dll_dir = Path(__file__).parent.parent / "src" / "inference_pio" / "plugins" / "common"
cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin"

# Adicionar diretórios ao DLL search path
os.add_dll_directory(str(dll_dir))
if os.path.exists(cuda_bin):
    os.add_dll_directory(cuda_bin)

# Adicionar ao PATH do Windows também (necessário para lazy_model_loader.dll)
os.environ['PATH'] = str(dll_dir) + os.pathsep + cuda_bin + os.pathsep + os.environ.get('PATH', '')

# Lista das 11 DLLs necessárias
DLLS = [
    'memory_guardian.dll',           # 1. Gerenciamento de memória
    'libswiglu_tensor_direct.dll',   # 2. MLP SwiGLU otimizado
    'attention_tensor_direct.dll',   # 3. Attention otimizado
    'libkv_cache_manager.dll',       # 4. Gerenciamento de KV Cache
    'libtoken_cache.dll',            # 5. Token Cache
    'libspeculative_decode.dll',     # 6. Speculative Decoding
    'lazy_model_loader.dll',         # 7. Carregamento sob demanda
    'tensor_ops.dll',                # 8. Operações de tensor
    'tensor_common.dll',             # 9. Tensor unificado
    'sampling_ops.dll',              # 10. Sampling
    'tokenizer.dll',                 # 11. Tokenizer
]

def main():
    print('=' * 70)
    print('Teste de Carregamento de DLLs - Inference-PIO')
    print('=' * 70)
    print(f'Diretório: {dll_dir}')
    print()

    loaded = 0
    failed = 0
    missing = 0

    for dll in DLLS:
        dll_path = dll_dir / dll
        if not dll_path.exists():
            print(f'[MISSING] {dll}')
            missing += 1
            continue
        try:
            # Carregar apenas pelo nome para usar o PATH
            handle = ctypes.CDLL(dll, winmode=0)
            size_kb = dll_path.stat().st_size / 1024
            print(f'[OK] {dll} ({size_kb:.1f} KB)')
            loaded += 1
        except Exception as e:
            print(f'[FAIL] {dll}: {e}')
            failed += 1

    print()
    print('=' * 70)
    print('RESUMO')
    print('=' * 70)
    print(f'Total:    {len(DLLS)} DLLs')
    print(f'Sucesso:  {loaded} DLLs carregadas')
    print(f'Falha:    {failed} DLLs com erro')
    print(f'Faltando: {missing} DLLs não encontradas')
    print('=' * 70)

    if failed > 0 or missing > 0:
        print('\n[FAIL] Nem todas as DLLs foram carregadas com sucesso')
        return 1
    else:
        print('\n[SUCCESS] Todas as DLLs carregadas com sucesso!')
        return 0

if __name__ == '__main__':
    import sys
    sys.exit(main())
