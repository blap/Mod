"""
CUDA Features - Detecção de GPU

Módulo para detecção de GPUs NVIDIA e obtenção de informações de hardware.
Zero dependências externas além de ctypes e Python stdlib.
"""

import ctypes
import logging
import os
import sys
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

# CUDA types
cudaError_t = ctypes.c_int
cudaDeviceProp = ctypes.c_void_p  # Simplificado - usaremos ctypes para carregar dinamicamente


def _try_import_pycuda() -> bool:
    """Tenta importar py_cuda para detecção precisa."""
    try:
        # Tentar import opcional de pycuda ou similar
        # Se não disponível, usamos fallback
        return False
    except ImportError:
        return False


def _check_nvidia_smi() -> bool:
    """Verifica se nvidia-smi está disponível no sistema."""
    try:
        if sys.platform == "win32":
            # Windows: tenta executar nvidia-smi
            import subprocess
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=count", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                count = int(result.stdout.strip())
                return count > 0
        else:
            # Linux: tenta executar nvidia-smi
            import subprocess
            result = subprocess.run(
                ["nvidia-smi", "-L"],
                capture_output=True,
                timeout=5
            )
            if result.returncode == 0 and b"GPU" in result.stdout:
                return True
    except (subprocess.SubprocessError, FileNotFoundError, ValueError):
        pass
    
    return False


def _get_cuda_runtime_path() -> Optional[str]:
    """Tenta encontrar o caminho da runtime CUDA."""
    # Caminhos comuns para cudart64_*.dll (Windows) ou libcudart.so (Linux)
    cuda_paths = [
        # Windows
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.7\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.2\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.7\bin",
        # Linux
        "/usr/local/cuda/lib64",
        "/usr/local/cuda/lib",
        "/opt/cuda/lib64",
        "/opt/cuda/lib",
    ]
    
    # Adicionar paths do ambiente
    if "CUDA_PATH" in os.environ:
        cuda_paths.insert(0, os.path.join(os.environ["CUDA_PATH"], "bin"))
    if "PATH" in os.environ:
        cuda_paths.extend(os.environ["PATH"].split(os.pathsep))
    
    # Procurar DLL/SO
    if sys.platform == "win32":
        lib_names = ["cudart64_12.dll", "cudart64_11.dll", "cudart64.dll"]
    else:
        lib_names = ["libcudart.so", "libcudart.so.12", "libcudart.so.11"]
    
    for lib_name in lib_names:
        for path in cuda_paths:
            lib_path = os.path.join(path, lib_name)
            if os.path.exists(lib_path):
                return lib_path
    
    return None


def detect_gpu() -> bool:
    """
    Detecta se GPU NVIDIA está disponível.
    
    Returns:
        bool: True se GPU NVIDIA disponível, False caso contrário.
    
    Example:
        >>> if detect_gpu():
        ...     print("GPU NVIDIA detectada!")
        ... else:
        ...     print("Nenhuma GPU NVIDIA encontrada")
    """
    # Método 1: Verificar nvidia-smi
    if _check_nvidia_smi():
        logger.info("GPU NVIDIA detectada via nvidia-smi")
        return True
    
    # Método 2: Verificar se DLL CUDA está disponível
    cuda_lib = _get_cuda_runtime_path()
    if cuda_lib:
        try:
            ctypes.CDLL(cuda_lib)
            logger.info(f"CUDA runtime encontrada: {cuda_lib}")
            return True
        except OSError:
            pass
    
    # Método 3: Verificar variáveis de ambiente
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        devices = os.environ["CUDA_VISIBLE_DEVICES"]
        if devices and devices != "-1":
            logger.info("GPU detectada via CUDA_VISIBLE_DEVICES")
            return True
    
    logger.info("Nenhuma GPU NVIDIA detectada")
    return False


def get_vram_free() -> int:
    """
    Retorna VRAM livre em MB.
    
    Returns:
        int: VRAM livre em MB, ou 0 se GPU indisponível.
    
    Example:
        >>> vram = get_vram_free()
        >>> print(f"VRAM livre: {vram} MB")
        VRAM livre: 4096 MB
    """
    if not detect_gpu():
        return 0
    
    # Tentar obter via nvidia-smi
    try:
        import subprocess
        if sys.platform == "win32":
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                vram_mb = int(result.stdout.strip().split("\n")[0])
                return vram_mb
        else:
            # Linux: parse output de nvidia-smi -L
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                vram_mb = int(result.stdout.strip().split("\n")[0])
                return vram_mb
    except (subprocess.SubprocessError, FileNotFoundError, ValueError, IndexError) as e:
        logger.warning(f"Não foi possível obter VRAM livre: {e}")
    
    # Fallback: estimativa conservadora
    return 512  # Assume pelo menos 512 MB disponíveis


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
    if not detect_gpu():
        return (0, 0)
    
    # Tentar obter via nvidia-smi
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5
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


def is_cuda_available() -> bool:
    """
    Verifica se CUDA está disponível.
    
    Returns:
        bool: True se CUDA disponível, False caso contrário.
    
    Example:
        >>> if is_cuda_available():
        ...     print("CUDA disponível!")
    """
    return detect_gpu()


def get_gpu_count() -> int:
    """
    Retorna número de GPUs NVIDIA disponíveis.
    
    Returns:
        int: Número de GPUs, ou 0 se nenhuma disponível.
    
    Example:
        >>> count = get_gpu_count()
        >>> print(f"GPUs disponíveis: {count}")
        GPUs disponíveis: 1
    """
    if not detect_gpu():
        return 0
    
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=count", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            return int(result.stdout.strip())
    except (subprocess.SubprocessError, FileNotFoundError, ValueError):
        pass
    
    # Assume 1 GPU se detectamos GPU mas não conseguimos contar
    return 1


def get_gpu_name(gpu_id: int = 0) -> str:
    """
    Retorna nome da GPU.
    
    Args:
        gpu_id: ID da GPU (0 para primeira GPU).
    
    Returns:
        str: Nome da GPU (ex: "NVIDIA GeForce RTX 3080"), ou "Unknown" se indisponível.
    
    Example:
        >>> name = get_gpu_name()
        >>> print(f"GPU: {name}")
        GPU: NVIDIA GeForce RTX 3080
    """
    if not detect_gpu():
        return "Unknown"
    
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            names = result.stdout.strip().split("\n")
            if gpu_id < len(names):
                return names[gpu_id]
    except (subprocess.SubprocessError, FileNotFoundError, IndexError):
        pass
    
    return "Unknown"


# Exportar funções públicas
__all__ = [
    "detect_gpu",
    "get_vram_free",
    "get_compute_capability",
    "is_cuda_available",
    "get_gpu_count",
    "get_gpu_name",
]
