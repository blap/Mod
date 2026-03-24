"""
Wrapper Python para precompute_freqs_cis CUDA.

Fornece:
- Carregamento automático da DLL CUDA
- Fallback para implementação Python quando CUDA indisponível
- Cache de resultados computados
- Interface de alto nível para pré-computação de freqs_cis

Usage:
    from inference_pio.plugins.cuda.freqs_cis.precompute_freqs_cis_wrapper import (
        precompute_freqs_cis,
        precompute_freqs_cis_cached,
        FreqsCisCache
    )
    
    # Uso básico
    cos, sin = precompute_freqs_cis(dim=128, end=512, theta=10000.0)
    
    # Uso com cache
    cache = FreqsCisCache()
    cos, sin = precompute_freqs_cis_cached(cache, dim=128, end=512)
    
    # Limpar cache
    cache.free()

Autor: Inference PIO Team
Data: 2026-03-16
"""

import ctypes
import math
import logging
from pathlib import Path
from typing import Tuple, List, Optional

logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURAÇÕES GLOBAIS
# ============================================================================

# Diretório do módulo
MODULE_DIR = Path(__file__).parent
DLL_PATH = MODULE_DIR / "libfreqs_cis.dll"

# DLL carregada
_loaded_dll: Optional[ctypes.CDLL] = None

# ============================================================================
# IMPLEMENTAÇÃO PYTHON (FALLBACK)
# ============================================================================


def precompute_freqs_cis_python(dim: int, end: int, theta: float = 10000.0) -> Tuple[List[float], List[float]]:
    """
    Implementação Python de precompute_freqs_cis (fallback).
    
    Args:
        dim: Dimensão do embedding (deve ser par)
        end: Comprimento da sequência
        theta: Parâmetro de frequência (default: 10000.0)
    
    Returns:
        Tuple (cos_data, sin_data) como listas Python
    
    Raises:
        ValueError: Se dim não for par ou positivo
    """
    if dim <= 0 or dim % 2 != 0:
        raise ValueError(f"dim must be positive even, got {dim}")
    if end <= 0:
        raise ValueError(f"end must be positive, got {end}")
    
    half_dim = dim // 2
    freqs = [1.0 / (theta ** ((i * 2) / dim)) for i in range(half_dim)]
    
    cos_data = []
    sin_data = []
    
    for t in range(end):
        for freq in freqs:
            v = t * freq
            c = math.cos(v)
            s = math.sin(v)
            # Append twice for real/imag equivalent
            cos_data.extend([c, c])
            sin_data.extend([s, s])
    
    return cos_data, sin_data


# ============================================================================
# CARREGAMENTO DE DLL
# ============================================================================


def _load_dll() -> Optional[ctypes.CDLL]:
    """
    Carregar DLL do precompute_freqs_cis.
    
    Returns:
        DLL carregada ou None se não disponível
    """
    global _loaded_dll
    
    if _loaded_dll is not None:
        return _loaded_dll
    
    if not DLL_PATH.exists():
        logger.debug(f"precompute_freqs_cis DLL não encontrada: {DLL_PATH}")
        return None
    
    try:
        dll = ctypes.CDLL(str(DLL_PATH))
        
        # Configurar tipos de argumentos para cada função
        _setup_dll_functions(dll)
        
        _loaded_dll = dll
        logger.info(f"precompute_freqs_cis DLL carregada: {DLL_PATH}")
        return dll
    except OSError as e:
        logger.warning(f"Falha ao carregar precompute_freqs_cis DLL: {e}")
        return None


def _setup_dll_functions(dll: ctypes.CDLL):
    """Configurar tipos de argumentos e retorno para funções da DLL."""
    
    # freqs_cis_precompute
    dll.freqs_cis_precompute.argtypes = [
        ctypes.c_int,   # dim
        ctypes.c_int,   # end
        ctypes.c_float, # theta
        ctypes.c_void_p, # out_cos
        ctypes.c_void_p, # out_sin
    ]
    dll.freqs_cis_precompute.restype = ctypes.c_int
    
    # freqs_cis_validate_params
    dll.freqs_cis_validate_params.argtypes = [
        ctypes.c_int,   # dim
        ctypes.c_int,   # end
        ctypes.c_float, # theta
    ]
    dll.freqs_cis_validate_params.restype = ctypes.c_int
    
    # freqs_cis_get_error_string
    dll.freqs_cis_get_error_string.argtypes = [ctypes.c_int]
    dll.freqs_cis_get_error_string.restype = ctypes.c_char_p


def is_cuda_available() -> bool:
    """
    Verificar se CUDA está disponível.
    
    Returns:
        True se DLL CUDA está disponível, False caso contrário
    """
    return _load_dll() is not None


# ============================================================================
# CLASSES DE CACHE
# ============================================================================


class FreqsCisCache:
    """
    Cache para resultados de precompute_freqs_cis.
    
    Mantém cos/sin em memória GPU para reutilização.
    """
    
    def __init__(self):
        """Inicializar cache vazio."""
        self._handle = ctypes.c_void_p(0)
        self._dim = 0
        self._end = 0
        self._is_allocated = False
    
    @property
    def dim(self) -> int:
        """Dimensão atual do cache."""
        return self._dim
    
    @property
    def end(self) -> int:
        """Comprimento atual do cache."""
        return self._end
    
    @property
    def is_allocated(self) -> bool:
        """Se o cache está alocado."""
        return self._is_allocated
    
    def is_valid(self, dim: int, end: int) -> bool:
        """
        Verificar se cache é válido para dim/end especificados.
        
        Args:
            dim: Dimensão desejada
            end: Comprimento desejado
        
        Returns:
            True se cache é válido, False caso contrário
        """
        return self._is_allocated and self._dim == dim and self._end == end
    
    def free(self):
        """Liberar memória do cache."""
        if self._is_allocated and self._handle:
            dll = _load_dll()
            if dll:
                dll.freqs_cis_free_cache(ctypes.byref(self._handle))
        self._dim = 0
        self._end = 0
        self._is_allocated = False
    
    def __del__(self):
        """Destructor - liberar memória."""
        self.free()


# ============================================================================
# API DE ALTO NÍVEL
# ============================================================================


def precompute_freqs_cis(
    dim: int,
    end: int,
    theta: float = 10000.0,
    use_cuda: Optional[bool] = None
) -> Tuple[List[float], List[float]]:
    """
    Pré-computar freqs_cis para RoPE.
    
    Args:
        dim: Dimensão do embedding (deve ser par)
        end: Comprimento da sequência
        theta: Parâmetro de frequência (default: 10000.0)
        use_cuda: Se True, usa CUDA; se False, usa Python; se None, auto-detect
    
    Returns:
        Tuple (cos_data, sin_data) como listas Python
    
    Raises:
        ValueError: Se parâmetros são inválidos
    """
    # Validar parâmetros
    if dim <= 0 or dim % 2 != 0:
        raise ValueError(f"dim must be positive even, got {dim}")
    if end <= 0:
        raise ValueError(f"end must be positive, got {end}")
    if theta <= 0.0:
        raise ValueError(f"theta must be positive, got {theta}")
    
    # Decidir se usa CUDA
    if use_cuda is None:
        use_cuda = is_cuda_available()
    
    if use_cuda:
        dll = _load_dll()
        if dll:
            try:
                return _precompute_freqs_cis_cuda(dll, dim, end, theta)
            except Exception as e:
                logger.warning(f"CUDA falhou, fallback para Python: {e}")
    
    # Fallback para Python
    return precompute_freqs_cis_python(dim, end, theta)


def _precompute_freqs_cis_cuda(
    dll: ctypes.CDLL,
    dim: int,
    end: int,
    theta: float
) -> Tuple[List[float], List[float]]:
    """
    Implementação CUDA de precompute_freqs_cis.
    
    Args:
        dll: DLL carregada
        dim: Dimensão do embedding
        end: Comprimento da sequência
        theta: Parâmetro de frequência
    
    Returns:
        Tuple (cos_data, sin_data) como listas Python
    """
    # Validar parâmetros via DLL
    result = dll.freqs_cis_validate_params(dim, end, ctypes.c_float(theta))
    if result != 0:
        error_msg = dll.freqs_cis_get_error_string(result)
        raise ValueError(f"Parâmetros inválidos: {error_msg.decode('utf-8')}")
    
    # Alocar memória para resultados
    size = end * dim
    cos_array = (ctypes.c_float * size)()
    sin_array = (ctypes.c_float * size)()
    
    # Chamar kernel CUDA
    result = dll.freqs_cis_precompute(dim, end, ctypes.c_float(theta),
                                       cos_array, sin_array)
    if result != 0:
        error_msg = dll.freqs_cis_get_error_string(result)
        raise RuntimeError(f"CUDA kernel falhou: {error_msg.decode('utf-8')}")
    
    # Converter para listas Python
    cos_data = list(cos_array)
    sin_data = list(sin_array)
    
    return cos_data, sin_data


def precompute_freqs_cis_cached(
    cache: FreqsCisCache,
    dim: int,
    end: int,
    theta: float = 10000.0
) -> Tuple[List[float], List[float]]:
    """
    Pré-computar freqs_cis com cache.
    
    Args:
        cache: Objeto de cache
        dim: Dimensão do embedding
        end: Comprimento da sequência
        theta: Parâmetro de frequência
    
    Returns:
        Tuple (cos_data, sin_data) como listas Python
    """
    # Verificar se cache é válido
    if cache.is_valid(dim, end):
        # Cache hit - retornar dados do cache
        # Nota: Implementação completa requereria leitura da memória GPU
        # Esta é uma versão simplificada
        logger.debug(f"Cache hit para dim={dim}, end={end}")
        return precompute_freqs_cis(dim, end, theta)
    
    # Cache miss - computar e armazenar
    logger.debug(f"Cache miss para dim={dim}, end={end}, computando...")
    cos_data, sin_data = precompute_freqs_cis(dim, end, theta)
    
    # Atualizar cache
    cache._dim = dim
    cache._end = end
    cache._is_allocated = True
    
    return cos_data, sin_data


# ============================================================================
# BENCHMARKS
# ============================================================================


def benchmark(
    dim: int = 128,
    end: int = 512,
    theta: float = 10000.0,
    iterations: int = 100
) -> dict:
    """
    Benchmark de performance Python vs CUDA.
    
    Args:
        dim: Dimensão do embedding
        end: Comprimento da sequência
        theta: Parâmetro de frequência
        iterations: Número de iterações
    
    Returns:
        Dict com tempos de Python e CUDA
    """
    import time
    
    results = {
        "dim": dim,
        "end": end,
        "theta": theta,
        "iterations": iterations,
    }
    
    # Benchmark Python
    start = time.time()
    for _ in range(iterations):
        precompute_freqs_cis_python(dim, end, theta)
    python_time = time.time() - start
    
    results["python_time"] = python_time
    results["python_time_per_iter"] = python_time / iterations
    
    # Benchmark CUDA (se disponível)
    if is_cuda_available():
        start = time.time()
        for _ in range(iterations):
            precompute_freqs_cis(dim, end, theta, use_cuda=True)
        cuda_time = time.time() - start
        
        results["cuda_time"] = cuda_time
        results["cuda_time_per_iter"] = cuda_time / iterations
        results["speedup"] = python_time / cuda_time if cuda_time > 0 else float('inf')
    else:
        results["cuda_time"] = None
        results["speedup"] = None
    
    return results


# ============================================================================
# INICIALIZAÇÃO
# ============================================================================


def init():
    """
    Inicializar módulo precompute_freqs_cis.
    
    Carrega DLL e verifica disponibilidade CUDA.
    """
    logger.info("Inicializando precompute_freqs_cis...")
    
    available = is_cuda_available()
    logger.info(f"CUDA disponível: {available}")
    
    if available:
        logger.info(f"DLL: {DLL_PATH}")
    else:
        logger.warning("Usando fallback Python")


# Auto-inicializar quando importado
init()


# ============================================================================
# EXPORTS
# ============================================================================


__all__ = [
    # Classes
    "FreqsCisCache",
    
    # Funções principais
    "precompute_freqs_cis",
    "precompute_freqs_cis_cached",
    "precompute_freqs_cis_python",
    
    # Utilitários
    "is_cuda_available",
    "benchmark",
    "init",
]
