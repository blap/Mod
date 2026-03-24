"""
CUDA DLL Loader - Carregamento de DLLs CUDA

Módulo para carregamento dinâmico de DLLs CUDA compiladas.
Suporta DLLs genéricas e DLLs específicas por arquitetura (sm_61, sm_75, sm_86, sm_89).
Zero dependências externas além de ctypes e Python stdlib.

Autor: Inference-PIO Team
Data: 2026-03-22
"""

import ctypes
import logging
import os
import sys
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Cache de DLLs carregadas
_loaded_dlls: Dict[str, ctypes.CDLL] = {}

# Arquitetura detectada (cache)
_detected_architecture: Optional[str] = None


def _get_lib_directory() -> str:
    """Retorna diretório onde as DLLs estão localizadas."""
    # Diretório deste arquivo
    current_dir = os.path.dirname(os.path.abspath(__file__))

    # Diretório lib dentro do plugin CUDA
    lib_dir = os.path.join(current_dir, "..", "lib")
    lib_dir = os.path.normpath(lib_dir)

    return lib_dir


def _find_dll(dll_name: str, architecture: Optional[str] = None) -> Optional[str]:
    """
    Procura DLL em vários diretórios.

    Args:
        dll_name: Nome da DLL (ex: "cuda_kernels", "cuda_norm", "cuda_attention").
        architecture: Arquitetura específica (ex: "sm61", "sm75", "sm86", "sm89").
                     Se None, tenta DLL genérica primeiro.

    Returns:
        str: Caminho completo para DLL, ou None se não encontrada.
    """
    # Normalizar nome da DLL
    if architecture:
        # DLL específica por arquitetura
        if sys.platform == "win32":
            base_name = dll_name.replace(".dll", "")
            dll_name = f"{base_name}_{architecture}.dll"
        else:
            base_name = dll_name.replace(".so", "").replace("lib", "")
            dll_name = f"lib{base_name}_{architecture}.so"
    else:
        # DLL genérica
        if sys.platform == "win32":
            if not dll_name.endswith(".dll"):
                dll_name = dll_name + ".dll"
        else:
            if not dll_name.endswith(".so"):
                dll_name = "lib" + dll_name + ".so"

    # Diretórios de busca
    search_paths = [
        _get_lib_directory(),  # plugins/cuda/lib/
        os.path.dirname(os.path.abspath(__file__)),  # plugins/cuda/utils/
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),  # plugins/cuda/
        os.getcwd(),  # Diretório atual
    ]

    # Adicionar paths do sistema
    if sys.platform == "win32":
        if "PATH" in os.environ:
            search_paths.extend(os.environ["PATH"].split(os.pathsep))
    else:
        if "LD_LIBRARY_PATH" in os.environ:
            search_paths.extend(os.environ["LD_LIBRARY_PATH"].split(os.pathsep))
        search_paths.extend([
            "/usr/local/lib",
            "/usr/lib",
        ])

    # Procurar DLL
    for path in search_paths:
        full_path = os.path.join(path, dll_name)
        if os.path.exists(full_path):
            return full_path

    return None


def _detect_architecture() -> Optional[str]:
    """
    Detecta arquitetura da GPU via nvidia-smi.

    Returns:
        str: Arquitetura (ex: "sm86") ou None se não detectada.
    """
    global _detected_architecture

    if _detected_architecture is not None:
        return _detected_architecture

    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        if result.returncode == 0:
            cap_str = result.stdout.strip().split("\n")[0]
            parts = cap_str.split(".")
            if len(parts) == 2:
                major = int(parts[0])
                minor = int(parts[1])

                # Mapear para arquitetura suportada
                if major >= 8 and minor >= 9:
                    _detected_architecture = "sm89"
                elif major >= 8 and minor >= 6:
                    _detected_architecture = "sm86"
                elif major >= 7 and minor >= 5:
                    _detected_architecture = "sm75"
                elif major >= 6 and minor >= 1:
                    _detected_architecture = "sm61"
                else:
                    _detected_architecture = "sm61"  # Fallback para Pascal

                logger.info(f"Arquitetura GPU detectada: {_detected_architecture} (Compute {major}.{minor})")
                return _detected_architecture
    except Exception as e:
        logger.debug(f"Não foi possível detectar arquitetura: {e}")

    # Fallback: None (usa DLL genérica)
    _detected_architecture = None
    return None


def load_cuda_dll(
    dll_name: str,
    architecture: Optional[str] = None,
    force_reload: bool = False
) -> Optional[ctypes.CDLL]:
    """
    Carrega uma DLL CUDA.

    Args:
        dll_name: Nome da DLL (ex: "cuda_kernels", "cuda_norm", "cuda_attention").
        architecture: Arquitetura específica (ex: "sm61", "sm75", "sm86", "sm89").
                     Se None, detecta automaticamente.
        force_reload: Se True, recarrega DLL mesmo se já estiver em cache.

    Returns:
        ctypes.CDLL: DLL carregada, ou None se falhou.

    Example:
        >>> dll = load_cuda_dll("cuda_kernels", "sm86")
        >>> if dll:
        ...     # Usar funções da DLL
        ...     dll.cuda_matmul(...)
    """
    # Detectar arquitetura se não especificada
    if architecture is None:
        architecture = _detect_architecture()

    # Verificar cache
    cache_key = f"{dll_name}_{architecture or 'generic'}"
    if not force_reload and cache_key in _loaded_dlls:
        logger.debug(f"DLL {cache_key} já carregada (cache)")
        return _loaded_dlls[cache_key]

    # Lista de arquiteturas para tentar (específica → genérica)
    arch_candidates = []
    if architecture:
        arch_candidates.append(architecture)
        # Adicionar fallbacks
        if architecture == "sm89":
            arch_candidates.extend(["sm86", "sm75", "sm61", None])
        elif architecture == "sm86":
            arch_candidates.extend(["sm75", "sm61", None])
        elif architecture == "sm75":
            arch_candidates.extend(["sm61", None])
        elif architecture == "sm61":
            arch_candidates.append(None)
    else:
        arch_candidates.append(None)  # Apenas genérica

    # Procurar e carregar DLL
    for arch in arch_candidates:
        dll_path = _find_dll(dll_name, arch)
        if dll_path:
            try:
                arch_str = arch or "genérica"
                logger.info(f"Carregando DLL: {dll_path} (arquitetura: {arch_str})")
                dll = ctypes.CDLL(dll_path)
                _loaded_dlls[cache_key] = dll
                logger.debug(f"DLL {dll_name} ({arch_str}) carregada com sucesso")
                return dll
            except OSError as e:
                logger.warning(f"Falha ao carregar DLL {dll_path}: {e}")

    logger.warning(f"DLL {dll_name} não encontrada em nenhuma arquitetura")
    return None


def unload_cuda_dll(dll_name: str, architecture: Optional[str] = None) -> bool:
    """
    Descarrega uma DLL CUDA.

    Args:
        dll_name: Nome da DLL.
        architecture: Arquitetura da DLL (ou None para genérica).

    Returns:
        bool: True se descarregada, False se não estava carregada.

    Example:
        >>> unload_cuda_dll("cuda_kernels", "sm86")
        True
    """
    cache_key = f"{dll_name}_{architecture or 'generic'}"
    if cache_key in _loaded_dlls:
        del _loaded_dlls[cache_key]
        logger.debug(f"DLL {cache_key} descarregada")
        return True

    return False


def load_all_dlls(architecture: Optional[str] = None) -> Dict[str, ctypes.CDLL]:
    """
    Carrega todas as DLLs CUDA disponíveis.

    Args:
        architecture: Arquitetura específica. Se None, detecta automaticamente.

    Returns:
        Dict[str, ctypes.CDLL]: Dicionário com DLLs carregadas.

    Example:
        >>> dlls = load_all_dlls("sm86")
        >>> for name, dll in dlls.items():
        ...     print(f"{name}: {dll}")
    """
    # Nomes de DLLs esperadas
    expected_dlls = [
        "cuda_kernels",
        "cuda_norm",
        "cuda_attention",
        "cuda_matmul",
        "cuda_softmax",
        "cuda_swiglu",
    ]

    loaded = {}
    for dll_name in expected_dlls:
        dll = load_cuda_dll(dll_name, architecture)
        if dll:
            loaded[dll_name] = dll

    return loaded


def unload_all_dlls() -> None:
    """Descarrega todas as DLLs."""
    global _loaded_dlls
    _loaded_dlls.clear()
    logger.debug("Todas DLLs descarregadas")


def is_dll_available(dll_name: str, architecture: Optional[str] = None) -> bool:
    """
    Verifica se DLL está disponível (carregada ou encontrada).

    Args:
        dll_name: Nome da DLL.
        architecture: Arquitetura específica (ou None para genérica).

    Returns:
        bool: True se disponível, False caso contrário.
    """
    # Verificar cache
    cache_key = f"{dll_name}_{architecture or 'generic'}"
    if cache_key in _loaded_dlls:
        return True

    # Verificar se existe
    dll_path = _find_dll(dll_name, architecture)
    return dll_path is not None


def get_dll_path(dll_name: str, architecture: Optional[str] = None) -> Optional[str]:
    """
    Retorna caminho completo de uma DLL.

    Args:
        dll_name: Nome da DLL.
        architecture: Arquitetura específica (ou None para genérica).

    Returns:
        str: Caminho completo, ou None se não encontrada.
    """
    return _find_dll(dll_name, architecture)


def get_detected_architecture() -> Optional[str]:
    """
    Retorna arquitetura detectada da GPU.

    Returns:
        str: Arquitetura detectada (ex: "sm86") ou None.

    Example:
        >>> arch = get_detected_architecture()
        >>> if arch:
        ...     print(f"Arquitetura: {arch}")
    """
    return _detected_architecture


def get_supported_architectures() -> List[str]:
    """
    Retorna lista de arquiteturas suportadas.

    Returns:
        List[str]: Lista de arquiteturas.

    Example:
        >>> archs = get_supported_architectures()
        >>> print(f"Arquiteturas suportadas: {archs}")
    """
    return ["sm61", "sm75", "sm86", "sm89"]


# Exportar funções públicas
__all__ = [
    "load_cuda_dll",
    "unload_cuda_dll",
    "load_all_dlls",
    "unload_all_dlls",
    "is_dll_available",
    "get_dll_path",
    "get_detected_architecture",
    "get_supported_architectures",
]
