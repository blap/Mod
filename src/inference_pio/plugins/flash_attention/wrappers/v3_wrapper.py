"""
Flash Attention V3 Wrapper

Wrapper para Flash Attention V3 (warp specialization).

Autor: Inference PIO Team
Data: 2026-03-22
"""

import ctypes
import math
from pathlib import Path
from typing import List, Optional, Tuple


class FlashAttentionV3Wrapper:
    """
    Wrapper para Flash Attention V3.

    Implementação com warp specialization para sm_80+.
    """

    def __init__(self):
        """Inicializa o wrapper V3."""
        self._dll: Optional[ctypes.CDLL] = None
        self._load_dll()

    def _load_dll(self) -> None:
        """Carrega DLL do Flash Attention V3."""
        dll_names = ["flash_attention_v3.dll", "flash_attention_3.dll"]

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
            func = self._dll.flash_attention_v3_forward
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
        Forward pass do Flash Attention V3.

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

        result = self._dll.flash_attention_v3_forward(
            Q_array, K_array, V_array, O_array,
            batch_size, num_heads, seq_len, head_dim,
            causal, None
        )

        if result != 0:
            return self._forward_python(Q, K, V, batch_size, num_heads, seq_len, head_dim, causal)

        return list(O_array)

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

    def is_available(self) -> bool:
        """Verifica se DLL está disponível."""
        return self._dll is not None


__all__ = ["FlashAttentionV3Wrapper"]
