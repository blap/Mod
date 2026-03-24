"""
Teste de Carga de Todas as DLLs CUDA

Valida que todas as DLLs compiladas podem ser carregadas via ctypes.
"""

import ctypes
import os
import sys

# Adicionar CUDA bin ao PATH para dependências
cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin"
os.add_dll_directory(cuda_bin)

# Diretório das DLLs
DLL_DIR = os.path.dirname(os.path.abspath(__file__))

# Lista de DLLs para testar
DLLS = [
    "cuda_attention.dll",
    "cuda_kernels.dll",
    "cuda_softmax.dll",
    "cuda_stream_manager.dll",
    "cuda_multi_stream_pipeline.dll",
    "cuda_async_prefetch.dll",
    "tensor_ops_cuda.dll",
    "flash_attention_unified.dll",
]

def test_dll_load(dll_name):
    """Testa carregamento de uma DLL."""
    dll_path = os.path.join(DLL_DIR, dll_name)
    
    if not os.path.exists(dll_path):
        print(f"  [FALHOU] {dll_name} - Arquivo não encontrado")
        return False
    
    try:
        lib = ctypes.CDLL(dll_path)
        print(f"  [OK] {dll_name} - Carregada com sucesso")
        
        # Testar função de init se existir
        init_func = getattr(lib, f"{dll_name.replace('.dll', '')}_init", None)
        if init_func:
            print(f"         -> Função de init encontrada")
        
        return True
    except Exception as e:
        print(f"  [FALHOU] {dll_name} - {e}")
        return False

def main():
    print("=" * 60)
    print("Teste de Carga de DLLs CUDA")
    print("=" * 60)
    print(f"Diretório: {DLL_DIR}")
    print()
    
    loaded = 0
    failed = 0
    
    for dll in DLLS:
        if test_dll_load(dll):
            loaded += 1
        else:
            failed += 1
    
    print()
    print("=" * 60)
    print(f"Resultado: {loaded}/{len(DLLS)} carregadas com sucesso")
    print("=" * 60)
    
    if loaded == len(DLLS):
        print("\n✅ TODAS AS DLLS FORAM CARREGADAS COM SUCESSO!")
        return 0
    else:
        print(f"\n❌ {failed} DLL(s) falharam ao carregar")
        return 1

if __name__ == "__main__":
    sys.exit(main())
