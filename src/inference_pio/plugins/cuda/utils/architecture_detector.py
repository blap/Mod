"""
CUDA Architecture Detector - Detecção de Arquitetura GPU

Módulo para detecção de arquitetura GPU e carregamento de DLLs otimizadas.
Zero dependências externas além de ctypes e Python stdlib.

Arquiteturas suportadas:
- sm_61 (Pascal) - GTX 10xx, RTX 3050 Mobile
- sm_75 (Turing) - RTX 20xx, GTX 16xx
- sm_86 (Ampere) - RTX 30xx, A100
- sm_89 (Ada) - RTX 40xx

Autor: Inference-PIO Team
Data: 2026-03-22
"""

import ctypes
import logging
import os
import sys
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Mapeamento de compute capability para arquitetura sm
COMPUTE_CAPABILITY_MAP: Dict[Tuple[int, int], str] = {
    (6, 1): "sm61",  # Pascal
    (7, 0): "sm70",  # Volta
    (7, 5): "sm75",  # Turing
    (8, 0): "sm80",  # Ampere (A100)
    (8, 6): "sm86",  # Ampere (RTX 30xx)
    (8, 9): "sm89",  # Ada (RTX 40xx mobile)
    (9, 0): "sm90",  # Hopper
}

# Lista de arquiteturas suportadas pelo projeto
SUPPORTED_ARCHITECTURES: List[str] = ["sm61", "sm75", "sm86", "sm89"]

# Nomes de DLLs por tipo
DLL_TYPES: List[str] = ["cuda_kernels", "cuda_norm", "cuda_attention"]


def get_compute_capability() -> Tuple[int, int]:
    """
    Retorna compute capability da GPU (major, minor).

    Returns:
        Tuple[int, int]: (major, minor) ou (0, 0) se GPU indisponível.

    Example:
        >>> major, minor = get_compute_capability()
        >>> print(f"Compute Capability: {major}.{minor}")
        Compute Capability: 8.6
    """
    # Tentar obter via nvidia-smi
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
            # Formato: "8.6" → (8, 6)
            parts = cap_str.split(".")
            if len(parts) == 2:
                major = int(parts[0])
                minor = int(parts[1])
                return (major, minor)
    except (subprocess.SubprocessError, FileNotFoundError, ValueError, IndexError) as e:
        logger.warning(f"Não foi possível obter compute capability: {e}")

    # Fallback: assume compute capability mínimo
    return (5, 0)  # Maxwell (suporte básico CUDA)


def compute_capability_to_arch(major: int, minor: int) -> Optional[str]:
    """
    Converte compute capability para string de arquitetura.

    Args:
        major: Major version (ex: 8)
        minor: Minor version (ex: 6)

    Returns:
        str: Arquitetura (ex: "sm86") ou None se não mapeada.

    Example:
        >>> arch = compute_capability_to_arch(8, 6)
        >>> print(f"Arquitetura: {arch}")
        Arquitetura: sm86
    """
    return COMPUTE_CAPABILITY_MAP.get((major, minor))


def get_architecture_for_dll(compute_cap: Tuple[int, int]) -> Optional[str]:
    """
    Retorna arquitetura recomendada para DLL baseada no compute capability.

    Args:
        compute_cap: Tuple (major, minor)

    Returns:
        str: Arquitetura recomendada ou None se não suportada.

    Example:
        >>> arch = get_architecture_for_dll((8, 6))
        >>> print(f"Arquitetura: {arch}")
        Arquitetura: sm86
    """
    major, minor = compute_cap

    # Tentar mapeamento exato
    arch = compute_capability_to_arch(major, minor)
    if arch and arch in SUPPORTED_ARCHITECTURES:
        return arch

    # Fallback para arquitetura compatível mais próxima
    # Regras de compatibilidade:
    # - sm_89 (Ada) pode usar sm_86 (Ampere)
    # - sm_86 (Ampere) pode usar sm_75 (Turing)
    # - sm_75 (Turing) pode usar sm_61 (Pascal)

    if major >= 8:
        return "sm86"  # Ampere ou superior usa Ampere
    elif major >= 7:
        return "sm75"  # Turing ou superior usa Turing
    elif major >= 6:
        return "sm61"  # Pascal ou superior usa Pascal

    return None  # Muito antigo


def detect_gpu_architecture() -> Optional[str]:
    """
    Detecta arquitetura da GPU NVIDIA disponível.

    Returns:
        str: Arquitetura detectada (ex: "sm86") ou None se GPU indisponível.

    Example:
        >>> arch = detect_gpu_architecture()
        >>> if arch:
        ...     print(f"GPU detectada: {arch}")
    """
    compute_cap = get_compute_capability()
    if compute_cap == (0, 0):
        return None

    return get_architecture_for_dll(compute_cap)


def find_architecture_dll(dll_type: str, architecture: Optional[str] = None) -> Optional[str]:
    """
    Encontra DLL específica para arquitetura com fallback.

    Args:
        dll_type: Tipo de DLL (ex: "cuda_kernels", "cuda_norm", "cuda_attention")
        architecture: Arquitetura alvo (ex: "sm86"). Se None, detecta automaticamente.

    Returns:
        str: Caminho para DLL encontrada ou None.

    Example:
        >>> dll_path = find_architecture_dll("cuda_kernels", "sm86")
        >>> if dll_path:
        ...     print(f"DLL encontrada: {dll_path}")
    """
    # Detectar arquitetura se não especificada
    if architecture is None:
        architecture = detect_gpu_architecture()

    # Diretório atual do módulo
    current_dir = os.path.dirname(os.path.abspath(__file__))
    plugin_dir = os.path.dirname(current_dir)  # plugins/cuda/

    # Lista de arquiteturas para tentar (específica → genérica)
    arch_candidates = []
    if architecture:
        arch_candidates.append(architecture)
        # Adicionar fallbacks
        if architecture == "sm89":
            arch_candidates.extend(["sm86", "sm75", "sm61"])
        elif architecture == "sm86":
            arch_candidates.extend(["sm75", "sm61"])
        elif architecture == "sm75":
            arch_candidates.append("sm61")

    # Adicionar DLL genérica como último fallback
    arch_candidates.append("")  # DLL genérica (sem sufixo)

    # Procurar DLL
    for arch in arch_candidates:
        if arch:
            dll_name = f"{dll_type}_{arch}.dll"
        else:
            dll_name = f"{dll_type}.dll"

        # Caminhos de busca
        search_paths = [
            os.path.join(plugin_dir, "lib"),  # plugins/cuda/lib/
            os.path.join(plugin_dir, "build", arch, "build") if arch else "",  # plugins/cuda/build/smXX/build/
            current_dir,  # plugins/cuda/utils/
            plugin_dir,  # plugins/cuda/
            os.getcwd(),  # Diretório atual
        ]

        for search_path in search_paths:
            if not search_path:
                continue
            dll_path = os.path.join(search_path, dll_name)
            if os.path.exists(dll_path):
                logger.info(f"DLL encontrada: {dll_path} (arquitetura: {arch or 'genérica'})")
                return dll_path

    logger.warning(f"DLL {dll_type} não encontrada para arquitetura {architecture}")
    return None


def load_architecture_dll(
    dll_type: str, architecture: Optional[str] = None, force_reload: bool = False
) -> Optional[ctypes.CDLL]:
    """
    Carrega DLL específica para arquitetura.

    Args:
        dll_type: Tipo de DLL (ex: "cuda_kernels", "cuda_norm", "cuda_attention")
        architecture: Arquitetura alvo. Se None, detecta automaticamente.
        force_reload: Se True, recarrega DLL mesmo se em cache.

    Returns:
        ctypes.CDLL: DLL carregada ou None se falhou.

    Example:
        >>> dll = load_architecture_dll("cuda_kernels", "sm86")
        >>> if dll:
        ...     # Usar funções da DLL
        ...     dll.cuda_matmul(...)
    """
    # Importar dll_loader para usar cache
    from .dll_loader import _loaded_dlls

    # Verificar cache
    dll_key = f"{dll_type}_{architecture or 'auto'}"
    if not force_reload and dll_key in _loaded_dlls:
        logger.debug(f"DLL {dll_key} já carregada (cache)")
        return _loaded_dlls[dll_key]

    # Encontrar DLL
    dll_path = find_architecture_dll(dll_type, architecture)
    if dll_path is None:
        logger.warning(f"DLL {dll_type} não encontrada")
        return None

    # Carregar DLL
    try:
        logger.info(f"Carregando DLL: {dll_path}")
        dll = ctypes.CDLL(dll_path)
        _loaded_dlls[dll_key] = dll
        logger.debug(f"DLL {dll_key} carregada com sucesso")
        return dll
    except OSError as e:
        logger.error(f"Falha ao carregar DLL {dll_path}: {e}")
        return None


def get_supported_architectures() -> List[str]:
    """
    Retorna lista de arquiteturas suportadas.

    Returns:
        List[str]: Lista de arquiteturas (ex: ["sm61", "sm75", "sm86", "sm89"])

    Example:
        >>> archs = get_supported_architectures()
        >>> print(f"Arquiteturas suportadas: {archs}")
    """
    return SUPPORTED_ARCHITECTURES.copy()


def get_architecture_name(architecture: str) -> str:
    """
    Retorna nome descritivo da arquitetura.

    Args:
        architecture: String de arquitetura (ex: "sm86")

    Returns:
        str: Nome descritivo (ex: "Ampere")

    Example:
        >>> name = get_architecture_name("sm86")
        >>> print(f"Arquitetura: {name}")
        Arquitetura: Ampere
    """
    names = {
        "sm61": "Pascal",
        "sm70": "Volta",
        "sm75": "Turing",
        "sm80": "Ampere (A100)",
        "sm86": "Ampere",
        "sm89": "Ada",
        "sm90": "Hopper",
    }
    return names.get(architecture, f"Unknown ({architecture})")


# Exportar funções públicas
__all__ = [
    "get_compute_capability",
    "compute_capability_to_arch",
    "get_architecture_for_dll",
    "detect_gpu_architecture",
    "find_architecture_dll",
    "load_architecture_dll",
    "get_supported_architectures",
    "get_architecture_name",
    "SUPPORTED_ARCHITECTURES",
    "DLL_TYPES",
]
