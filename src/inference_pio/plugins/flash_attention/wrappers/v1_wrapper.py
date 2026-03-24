"""
Flash Attention V1 Wrapper

Wrapper para Flash Attention V1 (tiled algorithm básico).

Autor: Inference PIO Team
Data: 2026-03-22
"""

import ctypes
import math
from pathlib import Path
from typing import List, Optional, Tuple


class FlashAttentionV1Wrapper:
    """
    Wrapper para Flash Attention V1.

    Implementação tiled algorithm básico para sm_61+.
    """

    def __init__(self):
        """Inicializa o wrapper V1."""
        self._dll: Optional[ctypes.CDLL] = None
        self._load_dll()

    def _load_dll(self) -> None:
        """Carrega DLL do Flash Attention V1."""
        dll_names = ["flash_attention_v1.dll", "flash_attention_1.dll"]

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
            func = self._dll.flash_attention_v1_forward_simple
            func.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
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
    ) -> List[float]:
        """
        Forward pass do Flash Attention V1.

        Args:
            Q: Query tensor flattened
            K: Key tensor flattened
            V: Value tensor flattened
            batch_size: Tamanho do batch
            num_heads: Número de heads
            seq_len: Comprimento da sequência
            head_dim: Dimensão do head

        Returns:
            Output tensor flattened
        """
        if self._dll is not None:
            return self._forward_cuda(Q, K, V, batch_size, num_heads, seq_len, head_dim)
        else:
            return self._forward_python(Q, K, V, batch_size, num_heads, seq_len, head_dim)

    def _forward_cuda(
        self,
        Q: List[float],
        K: List[float],
        V: List[float],
        batch_size: int,
        num_heads: int,
        seq_len: int,
        head_dim: int,
    ) -> List[float]:
        """Forward pass usando CUDA."""
        Q_array = (ctypes.c_float * len(Q))(*Q)
        K_array = (ctypes.c_float * len(K))(*K)
        V_array = (ctypes.c_float * len(V))(*V)
        O_array = (ctypes.c_float * len(Q))()

        result = self._dll.flash_attention_v1_forward_simple(
            Q_array, K_array, V_array, O_array,
            batch_size, num_heads, seq_len, head_dim,
            None
        )

        if result != 0:
            return self._forward_python(Q, K, V, batch_size, num_heads, seq_len, head_dim)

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
    ) -> List[float]:
        """Forward pass em Python puro."""
        scale = 1.0 / math.sqrt(head_dim)
        total_size = batch_size * num_heads * seq_len * head_dim
        O = [0.0] * total_size

        for b in range(batch_size):
            for h in range(num_heads):
                base = (b * num_heads + h) * seq_len * head_dim

                for i in range(seq_len):
                    for j in range(seq_len):
                        score = 0.0
                        for d in range(head_dim):
                            score += Q[base + i * head_dim + d] * K[base + j * head_dim + d]
                        score *= scale

                        for d in range(head_dim):
                            O[base + i * head_dim + d] += math.exp(score) * V[base + j * head_dim + d]

        return O

    def is_available(self) -> bool:
        """Verifica se DLL está disponível."""
        return self._dll is not None


__all__ = ["FlashAttentionV1Wrapper"]
