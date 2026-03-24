"""
Flash Attention V2 Wrapper

Wrapper para Flash Attention V2 (register sharing optimized).

Autor: Inference PIO Team
Data: 2026-03-22
"""

import ctypes
import math
from pathlib import Path
from typing import List, Optional, Tuple


class FlashAttentionV2Wrapper:
    """
    Wrapper para Flash Attention V2.

    Implementação com register sharing para reduzir shared memory
    e melhorar occupancy em GPUs Pascal.
    """

    def __init__(self):
        """Inicializa o wrapper V2."""
        self._dll: Optional[ctypes.CDLL] = None
        self._has_backward: bool = False
        self._load_dll()

    def _load_dll(self) -> None:
        """Carrega DLL do Flash Attention V2."""
        dll_names = ["flash_attention_v2.dll", "flash_attention_2.dll"]

        search_paths = [
            Path(__file__).parent.parent,
            Path(__file__).parent.parent / "build",
        ]

        for dll_name in dll_names:
            for base_path in search_paths:
                dll_path = base_path / dll_name
                if dll_path.exists():
                    try:
                        self._dll = ctypes.CDLL(str(dll_path))
                        self._setup_signatures()
                        return
                    except OSError:
                        continue

    def _setup_signatures(self) -> None:
        """Configura assinaturas da DLL."""
        if self._dll is None:
            return

        try:
            func = self._dll.flash_attention_v2_forward
            func.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_bool,
                ctypes.c_void_p,
            ]
            func.restype = ctypes.c_int
        except AttributeError:
            pass

        try:
            func = self._dll.flash_attention_v2_backward
            func.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_bool,
                ctypes.c_void_p,
            ]
            func.restype = ctypes.c_int
            self._has_backward = True
        except AttributeError:
            self._has_backward = False

    def forward(
        self,
        Q: List[float],
        K: List[float],
        V: List[float],
        batch_size: int,
        num_heads: int,
        seq_len: int,
        head_dim: int,
        causal: bool = False,
    ) -> List[float]:
        """
        Forward pass do Flash Attention V2.

        Args:
            Q: Query tensor flattened
            K: Key tensor flattened
            V: Value tensor flattened
            batch_size: Tamanho do batch
            num_heads: Número de heads
            seq_len: Comprimento da sequência
            head_dim: Dimensão do head
            causal: Se True, aplica máscara causal

        Returns:
            Output tensor flattened
        """
        if self._dll is not None:
            return self._forward_cuda(Q, K, V, batch_size, num_heads, seq_len, head_dim, causal)
        else:
            return self._forward_python(Q, K, V, batch_size, num_heads, seq_len, head_dim, causal)

    def _forward_cuda(
        self,
        Q: List[float],
        K: List[float],
        V: List[float],
        batch_size: int,
        num_heads: int,
        seq_len: int,
        head_dim: int,
        causal: bool,
    ) -> List[float]:
        """Forward pass usando CUDA."""
        Q_array = (ctypes.c_float * len(Q))(*Q)
        K_array = (ctypes.c_float * len(K))(*K)
        V_array = (ctypes.c_float * len(V))(*V)
        O_array = (ctypes.c_float * len(Q))()

        result = self._dll.flash_attention_v2_forward(
            Q_array, K_array, V_array, O_array,
            batch_size, num_heads, seq_len, head_dim,
            causal, None
        )

        if result != 0:
            return self._forward_python(Q, K, V, batch_size, num_heads, seq_len, head_dim, causal)

        return list(O_array)

    def backward(
        self,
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
    ) -> Tuple[List[float], List[float], List[float]]:
        """
        Backward pass do Flash Attention V2.

        Args:
            Q: Query tensor do forward
            K: Key tensor do forward
            V: Value tensor do forward
            O: Output do forward
            dO: Gradiente de O
            batch_size: Tamanho do batch
            num_heads: Número de heads
            seq_len: Comprimento da sequência
            head_dim: Dimensão do head
            causal: Se True, usa máscara causal

        Returns:
            dQ, dK, dV: Gradientes
        """
        # Usar CUDA apenas se DLL estiver disponível E tiver função backward
        if self._dll is not None and self._has_backward:
            return self._backward_cuda(Q, K, V, O, dO, batch_size, num_heads, seq_len, head_dim, causal)
        else:
            return self._backward_python(Q, K, V, O, dO, batch_size, num_heads, seq_len, head_dim, causal)

    def _backward_cuda(
        self,
        Q: List[float],
        K: List[float],
        V: List[float],
        O: List[float],
        dO: List[float],
        batch_size: int,
        num_heads: int,
        seq_len: int,
        head_dim: int,
        causal: bool,
    ) -> Tuple[List[float], List[float], List[float]]:
        """Backward pass usando CUDA."""
        Q_array = (ctypes.c_float * len(Q))(*Q)
        K_array = (ctypes.c_float * len(K))(*K)
        V_array = (ctypes.c_float * len(V))(*V)
        O_array = (ctypes.c_float * len(O))(*O)
        dO_array = (ctypes.c_float * len(dO))(*dO)

        tensor_size = batch_size * num_heads * seq_len * head_dim
        dQ_array = (ctypes.c_float * tensor_size)()
        dK_array = (ctypes.c_float * tensor_size)()
        dV_array = (ctypes.c_float * tensor_size)()

        result = self._dll.flash_attention_v2_backward(
            Q_array, K_array, V_array, O_array, dO_array,
            dQ_array, dK_array, dV_array,
            batch_size, num_heads, seq_len, head_dim,
            causal, None
        )

        if result != 0:
            return self._backward_python(Q, K, V, O, dO, batch_size, num_heads, seq_len, head_dim, causal)

        return (list(dQ_array), list(dK_array), list(dV_array))

    def _forward_python(
        self,
        Q: List[float],
        K: List[float],
        V: List[float],
        batch_size: int,
        num_heads: int,
        seq_len: int,
        head_dim: int,
        causal: bool,
    ) -> List[float]:
        """Forward pass em Python puro."""
        scale = 1.0 / math.sqrt(head_dim)
        total_size = batch_size * num_heads * seq_len * head_dim
        O = [0.0] * total_size

        for b in range(batch_size):
            for h in range(num_heads):
                base = (b * num_heads + h) * seq_len * head_dim

                scores = [[0.0] * seq_len for _ in range(seq_len)]
                for i in range(seq_len):
                    for j in range(seq_len):
                        s = 0.0
                        for d in range(head_dim):
                            s += Q[base + i * head_dim + d] * K[base + j * head_dim + d]
                        scores[i][j] = s * scale

                if causal:
                    for i in range(seq_len):
                        for j in range(i + 1, seq_len):
                            scores[i][j] = -1e9

                P = [[0.0] * seq_len for _ in range(seq_len)]
                for i in range(seq_len):
                    max_score = max(scores[i])
                    exp_sum = sum(math.exp(scores[i][j] - max_score) for j in range(seq_len))
                    for j in range(seq_len):
                        P[i][j] = math.exp(scores[i][j] - max_score) / (exp_sum + 1e-8)

                for i in range(seq_len):
                    for d in range(head_dim):
                        o_val = 0.0
                        for j in range(seq_len):
                            o_val += P[i][j] * V[base + j * head_dim + d]
                        O[base + i * head_dim + d] = o_val

        return O

    def _backward_python(
        self,
        Q: List[float],
        K: List[float],
        V: List[float],
        O: List[float],
        dO: List[float],
        batch_size: int,
        num_heads: int,
        seq_len: int,
        head_dim: int,
        causal: bool,
    ) -> Tuple[List[float], List[float], List[float]]:
        """Backward pass em Python puro."""
        scale = 1.0 / math.sqrt(head_dim)
        total_size = batch_size * num_heads * seq_len * head_dim

        dQ = [0.0] * total_size
        dK = [0.0] * total_size
        dV = [0.0] * total_size

        for b in range(batch_size):
            for h in range(num_heads):
                base = (b * num_heads + h) * seq_len * head_dim

                scores = [[0.0] * seq_len for _ in range(seq_len)]
                for i in range(seq_len):
                    for j in range(seq_len):
                        s = 0.0
                        for d in range(head_dim):
                            s += Q[base + i * head_dim + d] * K[base + j * head_dim + d]
                        scores[i][j] = s * scale

                if causal:
                    for i in range(seq_len):
                        for j in range(i + 1, seq_len):
                            scores[i][j] = -1e9

                P = [[0.0] * seq_len for _ in range(seq_len)]
                for i in range(seq_len):
                    max_score = max(scores[i])
                    exp_sum = sum(math.exp(scores[i][j] - max_score) for j in range(seq_len))
                    for j in range(seq_len):
                        P[i][j] = math.exp(scores[i][j] - max_score) / (exp_sum + 1e-8)

                dP = [[0.0] * seq_len for _ in range(seq_len)]
                for i in range(seq_len):
                    for j in range(seq_len):
                        for d in range(head_dim):
                            dP[i][j] += dO[base + i * head_dim + d] * V[base + j * head_dim + d]

                d_scores = [[0.0] * seq_len for _ in range(seq_len)]
                for i in range(seq_len):
                    dP_sum = sum(P[i][j] * dP[i][j] for j in range(seq_len))
                    for j in range(seq_len):
                        d_scores[i][j] = P[i][j] * (dP[i][j] - dP_sum)

                if causal:
                    for i in range(seq_len):
                        for j in range(i + 1, seq_len):
                            d_scores[i][j] = 0.0

                for i in range(seq_len):
                    for d in range(head_dim):
                        grad = 0.0
                        for j in range(seq_len):
                            grad += d_scores[i][j] * K[base + j * head_dim + d]
                        dQ[base + i * head_dim + d] = grad * scale

                for j in range(seq_len):
                    for d in range(head_dim):
                        grad = 0.0
                        for i in range(seq_len):
                            grad += d_scores[i][j] * Q[base + i * head_dim + d]
                        dK[base + j * head_dim + d] = grad * scale

                for j in range(seq_len):
                    for d in range(head_dim):
                        grad = 0.0
                        for i in range(seq_len):
                            grad += d_scores[i][j] * Q[base + i * head_dim + d]
                        dV[base + j * head_dim + d] = grad

        return (dQ, dK, dV)

    def is_available(self) -> bool:
        """Verifica se DLL está disponível."""
        return self._dll is not None

    def has_backward(self) -> bool:
        """Verifica se função backward está disponível na DLL."""
        return self._has_backward


__all__ = ["FlashAttentionV2Wrapper"]
