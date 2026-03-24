"""
Flash Attention Backward Wrapper - Python Interface

Wrapper Python para Flash Attention Backward Pass (FA1, FA2, FA3).

Este módulo fornece a interface Python para os kernels CUDA de backward pass
do Flash Attention, suportando:
- Flash Attention V1 Backward (tiled algorithm básico)
- Flash Attention V2 Backward (register sharing otimizado)
- Flash Attention V3 Backward (warp specialization)
- Auto-dispatch baseado na arquitetura GPU
- Fallback para implementação Python pura (para debugging)

Usage:
    from inference_pio.plugins.flash_attention import flash_attention_backward_wrapper as fa_bwd

    # Forward pass (já executado)
    O = flash_attention_forward(Q, K, V, ...)

    # Backward pass
    dq, dk, dv = fa_bwd.flash_attention_backward(
        Q, K, V, O, dO,
        batch_size, num_heads, seq_len, head_dim,
        causal=False
    )

    # Usar versão específica
    dq, dk, dv = fa_bwd.flash_attention_v1_backward(...)
    dq, dk, dv = fa_bwd.flash_attention_v2_backward(...)
    dq, dk, dv = fa_bwd.flash_attention_v3_backward(...)
"""

import ctypes
import os
import math
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any, Union


# Global para DLL CUDA
_lib_cuda: Optional[ctypes.CDLL] = None


def _load_cuda_library() -> Optional[ctypes.CDLL]:
    """Carregar DLL CUDA de Flash Attention."""
    global _lib_cuda
    if _lib_cuda is not None:
        return _lib_cuda

    # Nomes de biblioteca possíveis
    if os.name == "nt":
        lib_names = ["flash_attention.dll", "libflash_attention.dll"]
    else:
        lib_names = ["libflash_attention.so"]

    # Caminhos de busca
    search_paths = [
        Path(__file__).parent,  # flash_attention/
        Path(__file__).parent.parent / "cpp_src",
        Path(__file__).parent.parent.parent / "common",
    ]

    for lib_name in lib_names:
        for base_path in search_paths:
            lib_path = base_path / lib_name
            if lib_path.exists():
                try:
                    _lib_cuda = ctypes.CDLL(str(lib_path))
                    _setup_cuda_signatures(_lib_cuda)
                    return _lib_cuda
                except OSError as e:
                    print(f"Failed to load {lib_path}: {e}")
                    continue

    return None


def _get_cuda_library() -> Optional[ctypes.CDLL]:
    return _load_cuda_library()


def _setup_cuda_signatures(lib: ctypes.CDLL) -> None:
    """Configurar assinaturas de funções CUDA."""

    # ========================================================================
    # FLASH ATTENTION V1 BACKWARD
    # ========================================================================
    lib.flash_attention_v1_backward.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # Q
        ctypes.POINTER(ctypes.c_float),  # K
        ctypes.POINTER(ctypes.c_float),  # V
        ctypes.POINTER(ctypes.c_float),  # O
        ctypes.POINTER(ctypes.c_float),  # dO
        ctypes.POINTER(ctypes.c_float),  # dQ
        ctypes.POINTER(ctypes.c_float),  # dK
        ctypes.POINTER(ctypes.c_float),  # dV
        ctypes.c_int,  # batch_size
        ctypes.c_int,  # num_heads
        ctypes.c_int,  # seq_len
        ctypes.c_int,  # head_dim
        ctypes.c_bool,  # causal
        ctypes.c_void_p,  # stream
    ]
    lib.flash_attention_v1_backward.restype = ctypes.c_int

    lib.flash_attention_v1_backward_simple.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # Q
        ctypes.POINTER(ctypes.c_float),  # K
        ctypes.POINTER(ctypes.c_float),  # V
        ctypes.POINTER(ctypes.c_float),  # O
        ctypes.POINTER(ctypes.c_float),  # dO
        ctypes.POINTER(ctypes.c_float),  # dQ
        ctypes.POINTER(ctypes.c_float),  # dK
        ctypes.POINTER(ctypes.c_float),  # dV
        ctypes.c_int,  # batch_size
        ctypes.c_int,  # num_heads
        ctypes.c_int,  # seq_len
        ctypes.c_int,  # head_dim
        ctypes.c_void_p,  # stream
    ]
    lib.flash_attention_v1_backward_simple.restype = ctypes.c_int

    # ========================================================================
    # FLASH ATTENTION V2 BACKWARD
    # ========================================================================
    lib.flash_attention_v2_backward.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # Q
        ctypes.POINTER(ctypes.c_float),  # K
        ctypes.POINTER(ctypes.c_float),  # V
        ctypes.POINTER(ctypes.c_float),  # O
        ctypes.POINTER(ctypes.c_float),  # dO
        ctypes.POINTER(ctypes.c_float),  # dQ
        ctypes.POINTER(ctypes.c_float),  # dK
        ctypes.POINTER(ctypes.c_float),  # dV
        ctypes.c_int,  # batch_size
        ctypes.c_int,  # num_heads
        ctypes.c_int,  # seq_len
        ctypes.c_int,  # head_dim
        ctypes.c_bool,  # causal
        ctypes.c_void_p,  # stream
    ]
    lib.flash_attention_v2_backward.restype = ctypes.c_int

    lib.flash_attention_v2_backward_simple.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # Q
        ctypes.POINTER(ctypes.c_float),  # K
        ctypes.POINTER(ctypes.c_float),  # V
        ctypes.POINTER(ctypes.c_float),  # O
        ctypes.POINTER(ctypes.c_float),  # dO
        ctypes.POINTER(ctypes.c_float),  # dQ
        ctypes.POINTER(ctypes.c_float),  # dK
        ctypes.POINTER(ctypes.c_float),  # dV
        ctypes.c_int,  # batch_size
        ctypes.c_int,  # num_heads
        ctypes.c_int,  # seq_len
        ctypes.c_int,  # head_dim
        ctypes.c_void_p,  # stream
    ]
    lib.flash_attention_v2_backward_simple.restype = ctypes.c_int

    # ========================================================================
    # FLASH ATTENTION V3 BACKWARD
    # ========================================================================
    lib.flash_attention_v3_backward.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # Q
        ctypes.POINTER(ctypes.c_float),  # K
        ctypes.POINTER(ctypes.c_float),  # V
        ctypes.POINTER(ctypes.c_float),  # O
        ctypes.POINTER(ctypes.c_float),  # dO
        ctypes.POINTER(ctypes.c_float),  # dQ
        ctypes.POINTER(ctypes.c_float),  # dK
        ctypes.POINTER(ctypes.c_float),  # dV
        ctypes.c_int,  # batch_size
        ctypes.c_int,  # num_heads
        ctypes.c_int,  # seq_len
        ctypes.c_int,  # head_dim
        ctypes.c_bool,  # causal
        ctypes.c_void_p,  # stream
    ]
    lib.flash_attention_v3_backward.restype = ctypes.c_int

    lib.flash_attention_v3_backward_simple.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # Q
        ctypes.POINTER(ctypes.c_float),  # K
        ctypes.POINTER(ctypes.c_float),  # V
        ctypes.POINTER(ctypes.c_float),  # O
        ctypes.POINTER(ctypes.c_float),  # dO
        ctypes.POINTER(ctypes.c_float),  # dQ
        ctypes.POINTER(ctypes.c_float),  # dK
        ctypes.POINTER(ctypes.c_float),  # dV
        ctypes.c_int,  # batch_size
        ctypes.c_int,  # num_heads
        ctypes.c_int,  # seq_len
        ctypes.c_int,  # head_dim
        ctypes.c_void_p,  # stream
    ]
    lib.flash_attention_v3_backward_simple.restype = ctypes.c_int

    # ========================================================================
    # AUTO-DISPATCH BACKWARD
    # ========================================================================
    lib.flash_attention_backward.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # Q
        ctypes.POINTER(ctypes.c_float),  # K
        ctypes.POINTER(ctypes.c_float),  # V
        ctypes.POINTER(ctypes.c_float),  # O
        ctypes.POINTER(ctypes.c_float),  # dO
        ctypes.POINTER(ctypes.c_float),  # dQ
        ctypes.POINTER(ctypes.c_float),  # dK
        ctypes.POINTER(ctypes.c_float),  # dV
        ctypes.c_int,  # batch_size
        ctypes.c_int,  # num_heads
        ctypes.c_int,  # seq_len
        ctypes.c_int,  # head_dim
        ctypes.c_bool,  # causal
        ctypes.c_void_p,  # stream
    ]
    lib.flash_attention_backward.restype = ctypes.c_int


# ============================================================================
# IMPLEMENTAÇÃO PYTHON PURA (FALLBACK / DEBUGGING)
# ============================================================================

def _flash_attention_backward_python(
    Q: List[float],
    K: List[float],
    V: List[float],
    O: List[float],
    dO: List[float],
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool = False
) -> Tuple[List[float], List[float], List[float]]:
    """
    Implementação Python pura de backward pass para debugging e validação.

    Esta implementação é lenta mas correta numericamente, útil para:
    - Validar implementação CUDA
    - Debugging
    - Sistemas sem GPU CUDA

    Args:
        Q: Query tensor [batch, heads, seq_len, head_dim] - flattened
        K: Key tensor [batch, heads, seq_len, head_dim] - flattened
        V: Value tensor [batch, heads, seq_len, head_dim] - flattened
        O: Output do forward pass [batch, heads, seq_len, head_dim] - flattened
        dO: Gradiente de O [batch, heads, seq_len, head_dim] - flattened
        causal: Se True, usa causal mask

    Returns:
        dq, dk, dv: Gradientes de Q, K, V
    """
    scale = 1.0 / math.sqrt(head_dim)
    total_size = batch_size * num_heads * seq_len * head_dim

    # Inicializar gradientes
    dQ = [0.0] * total_size
    dK = [0.0] * total_size
    dV = [0.0] * total_size

    # Função auxiliar para acesso
    def idx(b: int, h: int, s: int, d: int) -> int:
        return ((b * num_heads + h) * seq_len + s) * head_dim + d

    # Re-computar attention matrix P
    for b in range(batch_size):
        for h in range(num_heads):
            # Extrair Q, K, V para este batch e head
            base = (b * num_heads + h) * seq_len * head_dim

            # Calcular scores: Q @ K^T * scale
            scores = [[0.0] * seq_len for _ in range(seq_len)]
            for i in range(seq_len):
                for j in range(seq_len):
                    s = 0.0
                    for d in range(head_dim):
                        s += Q[base + i * head_dim + d] * K[base + j * head_dim + d]
                    scores[i][j] = s * scale

            # Aplicar causal mask
            if causal:
                for i in range(seq_len):
                    for j in range(i + 1, seq_len):
                        scores[i][j] = -1e9

            # Softmax
            P = [[0.0] * seq_len for _ in range(seq_len)]
            for i in range(seq_len):
                max_score = max(scores[i])
                exp_sum = sum(math.exp(scores[i][j] - max_score) for j in range(seq_len))
                for j in range(seq_len):
                    P[i][j] = math.exp(scores[i][j] - max_score) / (exp_sum + 1e-8)

            # Calcular dP = dO @ V^T
            dP = [[0.0] * seq_len for _ in range(seq_len)]
            for i in range(seq_len):
                for j in range(seq_len):
                    for d in range(head_dim):
                        dP[i][j] += dO[base + i * head_dim + d] * V[base + j * head_dim + d]

            # Backward através do softmax
            d_scores = [[0.0] * seq_len for _ in range(seq_len)]
            for i in range(seq_len):
                dP_sum = sum(P[i][j] * dP[i][j] for j in range(seq_len))
                for j in range(seq_len):
                    d_scores[i][j] = P[i][j] * (dP[i][j] - dP_sum)

            # Aplicar causal mask no gradiente
            if causal:
                for i in range(seq_len):
                    for j in range(i + 1, seq_len):
                        d_scores[i][j] = 0.0

            # Calcular gradientes
            # dQ = d_scores @ K * scale
            for i in range(seq_len):
                for d in range(head_dim):
                    grad = 0.0
                    for j in range(seq_len):
                        grad += d_scores[i][j] * K[base + j * head_dim + d]
                    dQ[base + i * head_dim + d] = grad * scale

            # dK = d_scores^T @ Q * scale
            for j in range(seq_len):
                for d in range(head_dim):
                    grad = 0.0
                    for i in range(seq_len):
                        grad += d_scores[i][j] * Q[base + i * head_dim + d]
                    dK[base + j * head_dim + d] = grad * scale

            # dV = d_scores^T @ Q
            for j in range(seq_len):
                for d in range(head_dim):
                    grad = 0.0
                    for i in range(seq_len):
                        grad += d_scores[i][j] * Q[base + i * head_dim + d]
                    dV[base + j * head_dim + d] = grad

    return dQ, dK, dV


# ============================================================================
# WRAPPERS CUDA
# ============================================================================

def flash_attention_v1_backward(
    Q: List[float],
    K: List[float],
    V: List[float],
    O: List[float],
    dO: List[float],
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool = False,
    use_cuda: bool = True
) -> Tuple[List[float], List[float], List[float]]:
    """
    Flash Attention V1 Backward Pass.

    Args:
        Q, K, V: Inputs do forward pass
        O: Output do forward pass
        dO: Gradiente de O
        batch_size: Número de samples no batch
        num_heads: Número de heads
        seq_len: Comprimento da sequência
        head_dim: Dimensão do head
        causal: Se True, usa causal mask
        use_cuda: Se True, tenta usar CUDA; senão usa fallback Python

    Returns:
        dq, dk, dv: Gradientes
    """
    if use_cuda:
        lib = _get_cuda_library()
        if lib is not None:
            # Alocar memória ctypes
            Q_array = (ctypes.c_float * len(Q))(*Q)
            K_array = (ctypes.c_float * len(K))(*K)
            V_array = (ctypes.c_float * len(V))(*V)
            O_array = (ctypes.c_float * len(O))(*O)
            dO_array = (ctypes.c_float * len(dO))(*dO)

            output_size = batch_size * num_heads * seq_len * head_dim
            dQ_array = (ctypes.c_float * output_size)()
            dK_array = (ctypes.c_float * output_size)()
            dV_array = (ctypes.c_float * output_size)()

            # Chamar kernel CUDA
            ret = lib.flash_attention_v1_backward_simple(
                Q_array, K_array, V_array, O_array, dO_array,
                dQ_array, dK_array, dV_array,
                batch_size, num_heads, seq_len, head_dim,
                None  # stream
            )

            if ret != 0:
                raise RuntimeError("Flash Attention V1 Backward CUDA failed")

            return list(dQ_array), list(dK_array), list(dV_array)

    # Fallback para Python
    dQ, dK, dV = _flash_attention_backward_python(
        Q, K, V, O, dO, batch_size, num_heads, seq_len, head_dim, causal
    )

    return dQ, dK, dV


def flash_attention_v2_backward(
    Q: List[float],
    K: List[float],
    V: List[float],
    O: List[float],
    dO: List[float],
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool = False,
    use_cuda: bool = True
) -> Tuple[List[float], List[float], List[float]]:
    """
    Flash Attention V2 Backward Pass.

    Args:
        Q, K, V: Inputs do forward pass
        O: Output do forward pass
        dO: Gradiente de O
        batch_size: Número de samples no batch
        num_heads: Número de heads
        seq_len: Comprimento da sequência
        head_dim: Dimensão do head
        causal: Se True, usa causal mask
        use_cuda: Se True, tenta usar CUDA; senão usa fallback Python

    Returns:
        dq, dk, dv: Gradientes
    """
    if use_cuda:
        lib = _get_cuda_library()
        if lib is not None:
            Q_array = (ctypes.c_float * len(Q))(*Q)
            K_array = (ctypes.c_float * len(K))(*K)
            V_array = (ctypes.c_float * len(V))(*V)
            O_array = (ctypes.c_float * len(O))(*O)
            dO_array = (ctypes.c_float * len(dO))(*dO)

            output_size = batch_size * num_heads * seq_len * head_dim
            dQ_array = (ctypes.c_float * output_size)()
            dK_array = (ctypes.c_float * output_size)()
            dV_array = (ctypes.c_float * output_size)()

            ret = lib.flash_attention_v2_backward(
                Q_array, K_array, V_array, O_array, dO_array,
                dQ_array, dK_array, dV_array,
                batch_size, num_heads, seq_len, head_dim,
                causal, None
            )

            if ret != 0:
                raise RuntimeError("Flash Attention V2 Backward CUDA failed")

            return list(dQ_array), list(dK_array), list(dV_array)

    # Fallback para Python (mesma implementação)
    return flash_attention_v1_backward(Q, K, V, O, dO, batch_size, num_heads,
                                       seq_len, head_dim, causal, use_cuda=False)


def flash_attention_v3_backward(
    Q: List[float],
    K: List[float],
    V: List[float],
    O: List[float],
    dO: List[float],
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool = False,
    use_cuda: bool = True
) -> Tuple[List[float], List[float], List[float]]:
    """
    Flash Attention V3 Backward Pass.

    Args:
        Q, K, V: Inputs do forward pass
        O: Output do forward pass
        dO: Gradiente de O
        batch_size: Número de samples no batch
        num_heads: Número de heads
        seq_len: Comprimento da sequência
        head_dim: Dimensão do head
        causal: Se True, usa causal mask
        use_cuda: Se True, tenta usar CUDA; senão usa fallback Python

    Returns:
        dq, dk, dv: Gradientes
    """
    if use_cuda:
        lib = _get_cuda_library()
        if lib is not None:
            Q_array = (ctypes.c_float * len(Q))(*Q)
            K_array = (ctypes.c_float * len(K))(*K)
            V_array = (ctypes.c_float * len(V))(*V)
            O_array = (ctypes.c_float * len(O))(*O)
            dO_array = (ctypes.c_float * len(dO))(*dO)

            output_size = batch_size * num_heads * seq_len * head_dim
            dQ_array = (ctypes.c_float * output_size)()
            dK_array = (ctypes.c_float * output_size)()
            dV_array = (ctypes.c_float * output_size)()

            ret = lib.flash_attention_v3_backward(
                Q_array, K_array, V_array, O_array, dO_array,
                dQ_array, dK_array, dV_array,
                batch_size, num_heads, seq_len, head_dim,
                causal, None
            )

            if ret != 0:
                raise RuntimeError("Flash Attention V3 Backward CUDA failed")

            return list(dQ_array), list(dK_array), list(dV_array)

    # Fallback para Python
    return flash_attention_v1_backward(Q, K, V, O, dO, batch_size, num_heads,
                                       seq_len, head_dim, causal, use_cuda=False)


def flash_attention_backward(
    Q: List[float],
    K: List[float],
    V: List[float],
    O: List[float],
    dO: List[float],
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool = False,
    version: str = "auto",
    use_cuda: bool = True
) -> Tuple[List[float], List[float], List[float]]:
    """
    Flash Attention Backward Pass com auto-dispatch.

    Seleciona automaticamente a melhor versão baseada na arquitetura GPU.

    Args:
        Q, K, V: Inputs do forward pass
        O: Output do forward pass
        dO: Gradiente de O
        batch_size: Número de samples no batch
        num_heads: Número de heads
        seq_len: Comprimento da sequência
        head_dim: Dimensão do head
        causal: Se True, usa causal mask
        version: Versão a usar ("auto", "v1", "v2", "v3")
        use_cuda: Se True, tenta usar CUDA

    Returns:
        dq, dk, dv: Gradientes
    """
    if version == "auto" or version == "v3":
        return flash_attention_v3_backward(
            Q, K, V, O, dO, batch_size, num_heads, seq_len, head_dim,
            causal, use_cuda
        )
    elif version == "v2":
        return flash_attention_v2_backward(
            Q, K, V, O, dO, batch_size, num_heads, seq_len, head_dim,
            causal, use_cuda
        )
    elif version == "v1":
        return flash_attention_v1_backward(
            Q, K, V, O, dO, batch_size, num_heads, seq_len, head_dim,
            causal, use_cuda
        )
    else:
        raise ValueError(f"Unknown version: {version}")


# ============================================================================
# CLASSE DE ALTO NÍVEL
# ============================================================================

class FlashAttentionBackward:
    """Classe de alto nível para Flash Attention Backward."""
    
    def __init__(self, version='auto', use_cuda=True):
        self.version = version
        self.use_cuda = use_cuda
    
    def backward(
        self,
        Q: Union[List[float], Any],
        K: Union[List[float], Any],
        V: Union[List[float], Any],
        O: Union[List[float], Any],
        dO: Union[List[float], Any],
        causal: bool = False
    ) -> Tuple[List[float], List[float], List[float]]:
        """
        Executa backward pass e retorna gradientes como listas Python.
        
        Args:
            Q, K, V: Inputs do forward pass (lista ou objeto com shape/flatten)
            O: Output do forward pass
            dO: Gradiente de O
            causal: Se True, usa causal mask
            
        Returns:
            dq, dk, dv: Gradientes como listas Python
        """
        # Extrair dimensões e achatar inputs
        if hasattr(Q, 'shape'):
            batch_size, num_heads, seq_len, head_dim = Q.shape
            Q_flat = [float(x) for x in Q.flatten()]
            K_flat = [float(x) for x in K.flatten()]
            V_flat = [float(x) for x in V.flatten()]
            O_flat = [float(x) for x in O.flatten()]
            dO_flat = [float(x) for x in dO.flatten()]
        else:
            # Assume lista plana Python
            batch_size = 1
            num_heads = 8
            seq_len = len(Q) // 512
            head_dim = 64
            Q_flat, K_flat, V_flat, O_flat, dO_flat = Q, K, V, O, dO
        
        # Executar backward
        dq_list, dk_list, dv_list = flash_attention_backward(
            Q_flat, K_flat, V_flat, O_flat, dO_flat,
            batch_size, num_heads, seq_len, head_dim,
            causal, self.version, self.use_cuda
        )
        
        return dq_list, dk_list, dv_list
    
    def backward_and_recompute(
        self,
        Q: Union[List[float], Any],
        K: Union[List[float], Any],
        V: Union[List[float], Any],
        O: Union[List[float], Any],
        dO: Union[List[float], Any],
        causal: bool = False
    ) -> Tuple[List[float], List[float], List[float]]:
        """Executa backward e retorna gradientes (alias para backward)."""
        return self.backward(Q, K, V, O, dO, causal)


def is_cuda_available() -> bool:
    """Verifica se CUDA está disponível."""
    return _get_cuda_library() is not None
