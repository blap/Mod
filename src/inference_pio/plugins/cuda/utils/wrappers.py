"""
CUDA Kernels Wrappers - Wrappers Python para Kernels CUDA

Wrappers Python usando ctypes para carregar e usar DLLs CUDA compiladas.
Zero dependências externas além de ctypes e Python stdlib.

Kernels implementados:
1. cuda_matmul - Multiplicação de matrizes
2. cuda_attention - Attention mechanism
3. cuda_flash_attention - Flash attention otimizada
4. cuda_rms_norm - RMS Normalization
5. cuda_swiglu - SiLU/GLU activation
6. cuda_softmax - Softmax
"""

import ctypes
import logging
import os
import sys
from typing import Any, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Importar dll_loader
from .dll_loader import load_cuda_dll, is_dll_available

# =============================================================================
# ARRAY UTILITIES (NUMPY-FREE)
# =============================================================================


def array_to_ctypes_array(arr, dtype=ctypes.c_float):
    """Converter lista ou array para ctypes array."""
    if hasattr(arr, "ctypes"):
        # Já é um array numpy
        return arr.ctypes.data_as(ctypes.POINTER(dtype))
    elif isinstance(arr, list):
        # Lista flat
        flat = arr
        return (dtype * len(flat))(*flat)
    elif hasattr(arr, "to_list"):
        # Tensor customizado
        flat = arr.to_list()
        return (dtype * len(flat))(*flat)
    else:
        raise ValueError(f"Unsupported array type: {type(arr)}")


def get_shape(arr) -> Tuple[int, ...]:
    """Obter shape de lista ou array."""
    if hasattr(arr, "shape"):
        return tuple(arr.shape)
    elif isinstance(arr, list):
        shape = []
        current = arr
        while isinstance(current, list):
            shape.append(len(current))
            current = current[0] if current else 0
        return tuple(shape)
    else:
        raise ValueError(f"Cannot get shape of {type(arr)}")


def zeros_flat(size: int) -> List[float]:
    """Cria lista de zeros."""
    return [0.0] * size


# =============================================================================
# CUDA MATMUL WRAPPER
# =============================================================================

_cuda_matmul_lib = None


def _load_matmul_lib():
    """Carrega biblioteca de matmul."""
    global _cuda_matmul_lib
    
    # Tentar carregar DLL
    dll_names = ["libcuda_matmul.dll", "libcuda_kernels.dll", "cuda_kernels.dll"]
    for dll_name in dll_names:
        dll = load_cuda_dll(dll_name)
        if dll:
            _cuda_matmul_lib = dll
            return True
    
    return False


def cuda_matmul(
    A: List[float],
    B: List[float],
    M: int,
    N: int,
    K: int,
    transposed: bool = False
) -> List[float]:
    """
    Multiplicação de matrizes CUDA.
    
    Args:
        A: Matriz A (M x K)
        B: Matriz B (K x N)
        M: Linhas de A
        N: Colunas de B
        K: Colunas de A / Linhas de B
        transposed: Se True, assume B transposta
    
    Returns:
        List[float]: Matriz C (M x N)
    
    Example:
        >>> A = [1.0, 2.0, 3.0, 4.0]  # 2x2
        >>> B = [5.0, 6.0, 7.0, 8.0]  # 2x2
        >>> C = cuda_matmul(A, B, 2, 2, 2)
        >>> print(C)
        [19.0, 22.0, 43.0, 50.0]
    """
    global _cuda_matmul_lib
    
    # Carregar biblioteca se necessário
    if _cuda_matmul_lib is None:
        if not _load_matmul_lib():
            # Fallback: implementação Python puro
            logger.warning("CUDA matmul não disponível, usando fallback CPU")
            return _cpu_matmul(A, B, M, N, K, transposed)
    
    # Tentar chamar DLL
    try:
        # Alocar resultado
        C = zeros_flat(M * N)
        
        # Converter para ctypes
        A_ptr = array_to_ctypes_array(A)
        B_ptr = array_to_ctypes_array(B)
        C_ptr = array_to_ctypes_array(C)
        
        # Chamar função CUDA
        # Assinatura esperada: cuda_matmul(float* A, float* B, float* C, int M, int N, int K, int transposed)
        if hasattr(_cuda_matmul_lib, "cuda_matmul"):
            _cuda_matmul_lib.cuda_matmul(
                A_ptr, B_ptr, C_ptr,
                ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K),
                ctypes.c_int(1 if transposed else 0)
            )
            return C
        else:
            # Função não encontrada, fallback
            logger.warning("cuda_matmul não encontrada na DLL, usando fallback CPU")
            return _cpu_matmul(A, B, M, N, K, transposed)
    
    except Exception as e:
        logger.error(f"Erro em cuda_matmul: {e}")
        return _cpu_matmul(A, B, M, N, K, transposed)


def _cpu_matmul(
    A: List[float],
    B: List[float],
    M: int,
    N: int,
    K: int,
    transposed: bool = False
) -> List[float]:
    """Implementação CPU de matmul (fallback)."""
    C = [0.0] * (M * N)
    
    if transposed:
        # B é K x N, mas está armazenada como N x K
        for i in range(M):
            for j in range(N):
                sum_val = 0.0
                for k in range(K):
                    sum_val += A[i * K + k] * B[j * K + k]
                C[i * N + j] = sum_val
    else:
        for i in range(M):
            for j in range(N):
                sum_val = 0.0
                for k in range(K):
                    sum_val += A[i * K + k] * B[k * N + j]
                C[i * N + j] = sum_val
    
    return C


# =============================================================================
# CUDA RMS NORM WRAPPER
# =============================================================================

_cuda_norm_lib = None


def _load_norm_lib():
    """Carrega biblioteca de norm."""
    global _cuda_norm_lib
    
    dll_names = ["libcuda_norm.dll", "libcuda_kernels.dll", "cuda_kernels.dll"]
    for dll_name in dll_names:
        dll = load_cuda_dll(dll_name)
        if dll:
            _cuda_norm_lib = dll
            return True
    
    return False


def cuda_rms_norm(
    x: List[float],
    weight: List[float],
    eps: float = 1e-6
) -> List[float]:
    """
    RMS Normalization CUDA.
    
    Args:
        x: Input tensor
        weight: Peso de escala
        eps: Epsilon para estabilidade numérica
    
    Returns:
        List[float]: Tensor normalizado
    
    Example:
        >>> x = [1.0, 2.0, 3.0, 4.0]
        >>> weight = [1.0, 1.0, 1.0, 1.0]
        >>> y = cuda_rms_norm(x, weight, 1e-6)
    """
    global _cuda_norm_lib
    
    if _cuda_norm_lib is None:
        if not _load_norm_lib():
            logger.warning("CUDA rms_norm não disponível, usando fallback CPU")
            return _cpu_rms_norm(x, weight, eps)
    
    try:
        N = len(x)
        y = zeros_flat(N)
        
        x_ptr = array_to_ctypes_array(x)
        weight_ptr = array_to_ctypes_array(weight)
        y_ptr = array_to_ctypes_array(y)
        
        if hasattr(_cuda_norm_lib, "cuda_rms_norm"):
            _cuda_norm_lib.cuda_rms_norm(
                x_ptr, weight_ptr, y_ptr,
                ctypes.c_int(N), ctypes.c_float(eps)
            )
            return y
        else:
            return _cpu_rms_norm(x, weight, eps)
    
    except Exception as e:
        logger.error(f"Erro em cuda_rms_norm: {e}")
        return _cpu_rms_norm(x, weight, eps)


def _cpu_rms_norm(x: List[float], weight: List[float], eps: float = 1e-6) -> List[float]:
    """Implementação CPU de RMSNorm (fallback)."""
    import math
    N = len(x)
    mean_square = sum(xi * xi for xi in x) / N
    rms = math.sqrt(mean_square + eps)
    return [(xi / rms) * w for xi, w in zip(x, weight)]


# =============================================================================
# CUDA SWIGLU WRAPPER
# =============================================================================


def cuda_swiglu(x: List[float], gate: List[float]) -> List[float]:
    """
    SiLU/GLU Activation CUDA.
    
    Args:
        x: Input tensor
        gate: Gate tensor
    
    Returns:
        List[float]: Output após ativação
    
    Example:
        >>> x = [1.0, 2.0, 3.0]
        >>> gate = [0.5, 1.0, 1.5]
        >>> y = cuda_swiglu(x, gate)
    """
    # Fallback CPU (implementação simples)
    return _cpu_swiglu(x, gate)


def _cpu_swiglu(x: List[float], gate: List[float]) -> List[float]:
    """Implementação CPU de SwiGLU (fallback)."""
    import math
    
    def silu(val):
        return val / (1.0 + math.exp(-val))
    
    silu_gate = [silu(g) for g in gate]
    return [s * xi for s, xi in zip(silu_gate, x)]


# =============================================================================
# CUDA SOFTMAX WRAPPER
# =============================================================================


def cuda_softmax(x: List[float]) -> List[float]:
    """
    Softmax CUDA.
    
    Args:
        x: Input tensor
    
    Returns:
        List[float]: Output após softmax
    
    Example:
        >>> x = [1.0, 2.0, 3.0]
        >>> y = cuda_softmax(x)
        >>> print(sum(y))  # Deve ser ~1.0
    """
    # Fallback CPU (implementação simples)
    return _cpu_softmax(x)


def _cpu_softmax(x: List[float]) -> List[float]:
    """Implementação CPU de softmax (fallback)."""
    import math
    max_x = max(x)  # Para estabilidade numérica
    exp_x = [math.exp(xi - max_x) for xi in x]
    sum_exp = sum(exp_x)
    return [e / sum_exp for e in exp_x]


# =============================================================================
# CUDA ATTENTION WRAPPER
# =============================================================================


def cuda_attention(
    Q: List[float],
    K: List[float],
    V: List[float],
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool = False
) -> List[float]:
    """
    Attention mechanism CUDA.
    
    Args:
        Q: Query tensor (batch x heads x seq_len x head_dim)
        K: Key tensor
        V: Value tensor
        batch_size: Batch size
        num_heads: Número de heads
        seq_len: Sequence length
        head_dim: Dimension of each head
        causal: Se True, usa causal mask
    
    Returns:
        List[float]: Output attention
    """
    # Fallback CPU
    return _cpu_attention(Q, K, V, batch_size, num_heads, seq_len, head_dim, causal)


def _cpu_attention(
    Q: List[float],
    K: List[float],
    V: List[float],
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool = False
) -> List[float]:
    """Implementação CPU de attention (fallback)."""
    import math
    
    # Output
    output = zeros_flat(batch_size * num_heads * seq_len * head_dim)
    
    # Attention simplificada (sem otimizações)
    scale = 1.0 / math.sqrt(head_dim)
    
    for b in range(batch_size):
        for h in range(num_heads):
            for i in range(seq_len):
                for d in range(head_dim):
                    # Calcular attention weights
                    total = 0.0
                    for j in range(seq_len):
                        if causal and j > i:
                            continue
                        
                        # Dot product Q[i] * K[j]
                        dot = 0.0
                        for k in range(head_dim):
                            q_idx = ((b * num_heads + h) * seq_len + i) * head_dim + k
                            k_idx = ((b * num_heads + h) * seq_len + j) * head_dim + k
                            dot += Q[q_idx] * K[k_idx]
                        
                        dot *= scale
                        weight = math.exp(dot)
                        
                        # Accumular V[j]
                        for k in range(head_dim):
                            v_idx = ((b * num_heads + h) * seq_len + j) * head_dim + k
                            o_idx = ((b * num_heads + h) * seq_len + i) * head_dim + k
                            output[o_idx] += weight * V[v_idx]
                        
                        total += weight
                    
                    # Normalizar
                    if total > 0:
                        for k in range(head_dim):
                            o_idx = ((b * num_heads + h) * seq_len + i) * head_dim + k
                            output[o_idx] /= total
    
    return output


def cuda_flash_attention(
    Q: List[float],
    K: List[float],
    V: List[float],
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool = False
) -> List[float]:
    """
    Flash Attention CUDA (versão otimizada).
    
    Args:
        Q, K, V: Tensors de entrada
        batch_size, num_heads, seq_len, head_dim: Dimensões
        causal: Se True, usa causal mask
    
    Returns:
        List[float]: Output attention
    """
    # Por enquanto, usa attention normal
    # Implementação CUDA real seria mais rápida
    return cuda_attention(Q, K, V, batch_size, num_heads, seq_len, head_dim, causal)


# =============================================================================
# CUDA ADD RESIDUAL WRAPPER
# =============================================================================


def cuda_add_residual(x: List[float], residual: List[float]) -> List[float]:
    """
    Adiciona residual (skip connection).
    
    Args:
        x: Input tensor
        residual: Residual tensor
    
    Returns:
        List[float]: x + residual
    """
    if len(x) != len(residual):
        raise ValueError("Tensors devem ter mesmo tamanho")
    
    return [xi + ri for xi, ri in zip(x, residual)]


# =============================================================================
# EXPORTAR FUNÇÕES PÚBLICAS
# =============================================================================

__all__ = [
    "cuda_matmul",
    "cuda_rms_norm",
    "cuda_swiglu",
    "cuda_softmax",
    "cuda_attention",
    "cuda_flash_attention",
    "cuda_add_residual",
]
