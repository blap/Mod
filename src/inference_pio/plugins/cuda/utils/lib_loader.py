"""
CUDA DLL Loader - Carregamento de DLLs CUDA

Módulo para carregamento dinâmico de DLLs CUDA compiladas.
Suporta DLLs genéricas e DLLs específicas por arquitetura (sm_61, sm_75, sm_86, sm_89).
Zero dependências externas além de ctypes e Python stdlib.

Autor: Inference-PIO Team
Data: 2026-03-22
"""

# Re-exportar funções do cuda_dll_loader para compatibilidade
from .cuda_dll_loader import (
    load_cuda_dll,
    unload_cuda_dll,
    load_all_dlls,
    unload_all_dlls,
    is_dll_available,
    get_dll_path,
    get_detected_architecture,
    get_supported_architectures,
)

# Alias para load_backend_lib (compatibilidade com código legado)
load_backend_lib = load_cuda_dll

__all__ = [
    "load_cuda_dll",
    "unload_cuda_dll",
    "load_all_dlls",
    "unload_all_dlls",
    "is_dll_available",
    "get_dll_path",
    "get_detected_architecture",
    "get_supported_architectures",
    "load_backend_lib",  # Alias para compatibilidade
]
