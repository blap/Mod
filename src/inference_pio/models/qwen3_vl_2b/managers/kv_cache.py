#!/usr/bin/env python
"""
KV Cache Manager para Geração de Texto

Implementa KV cache para evitar recomputação de K/V em geração de texto.
"""

from typing import Optional, Tuple

from inference_pio.core.engine.backend import Tensor


class KVCacheManager:
    """
    Gerenciador de KV Cache para geração eficiente.

    Armazena K/V de tokens anteriores para evitar recomputação.
    """

    def __init__(
        self,
        max_batch: int = 1,
        max_seq: int = 512,
        num_heads: int = 16,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        device: str = "cpu",
    ):
        self.max_batch = max_batch
        self.max_seq = max_seq
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.device = device

        # Cache K/V [batch, seq, num_kv_heads, head_dim]
        self.k_cache: Optional[Tensor] = None
        self.v_cache: Optional[Tensor] = None
        self.seq_len = 0

    def init_cache(self):
        """Inicializar cache vazio."""
        shape = [self.max_batch, self.max_seq, self.num_kv_heads, self.head_dim]
        self.k_cache = Tensor(shape, device=self.device)
        self.k_cache.load(
            [0.0] * (self.max_batch * self.max_seq * self.num_kv_heads * self.head_dim)
        )

        self.v_cache = Tensor(shape, device=self.device)
        self.v_cache.load(
            [0.0] * (self.max_batch * self.max_seq * self.num_kv_heads * self.head_dim)
        )

        self.seq_len = 0

    def update(self, k: Tensor, v: Tensor, start_pos: int):
        """
        Atualizar cache com novos K/V.

        Args:
            k: Key tensor [batch, seq, num_kv_heads, head_dim]
            v: Value tensor [batch, seq, num_kv_heads, head_dim]
            start_pos: Posição inicial no cache
        """
        if self.k_cache is None:
            self.init_cache()

        # Copiar novos K/V para o cache
        # (implementação simplificada - em produção usaria tensor_set_slice)
        k_list = k.to_list()
        v_list = v.to_list()

        cache_k_list = self.k_cache.to_list()
        cache_v_list = self.v_cache.to_list()

        # Copiar para posições corretas
        batch_size = k.shape[0]
        seq_len = k.shape[1]

        for b in range(batch_size):
            for s in range(seq_len):
                for h in range(self.num_kv_heads):
                    for d in range(self.head_dim):
                        idx = (
                            (b * self.max_seq + start_pos + s) * self.num_kv_heads + h
                        ) * self.head_dim + d
                        src_idx = ((b * seq_len + s) * self.num_kv_heads + h) * self.head_dim + d
                        cache_k_list[idx] = k_list[src_idx]
                        cache_v_list[idx] = v_list[src_idx]

        self.k_cache.load(cache_k_list)
        self.v_cache.load(cache_v_list)
        self.seq_len = start_pos + seq_len

    def get(self, end_pos: int) -> Tuple[Tensor, Tensor]:
        """
        Obter K/V cache até end_pos.

        Returns:
            k_cache, v_cache: Tensores [batch, end_pos, num_kv_heads, head_dim]
        """
        if self.k_cache is None:
            return None, None

        # Slice do cache até end_pos
        k_list = self.k_cache.to_list()
        v_list = self.v_cache.to_list()

        shape = [self.max_batch, end_pos, self.num_kv_heads, self.head_dim]
        k_out = Tensor(shape, device=self.device)
        v_out = Tensor(shape, device=self.device)

        k_out_list = []
        v_out_list = []

        for b in range(self.max_batch):
            for s in range(end_pos):
                for h in range(self.num_kv_heads):
                    for d in range(self.head_dim):
                        idx = ((b * self.max_seq + s) * self.num_kv_heads + h) * self.head_dim + d
                        k_out_list.append(k_list[idx])
                        v_out_list.append(v_list[idx])

        k_out.load(k_out_list)
        v_out.load(v_out_list)

        return k_out, v_out

    def reset(self):
        """Resetar cache para nova geração."""
        self.seq_len = 0
        if self.k_cache is not None:
            self.k_cache.load([0.0] * self.k_cache.size)
        if self.v_cache is not None:
            self.v_cache.load([0.0] * self.v_cache.size)

    def get_cache(self, layer_idx: int):
        """
        Obter cache K/V para uma camada específica.
        
        Args:
            layer_idx: Índice da camada
            
        Returns:
            Tuple (key, value) ou None se cache não inicializado
        """
        if self.k_cache is None or self.v_cache is None:
            return None
        # Retorna o cache completo (implementação simplificada)
        return (self.k_cache, self.v_cache)

    def reset_cache(self):
        """Resetar o cache completamente."""
        self.reset()

    def update_cache(self, layer_idx: int, key: Tensor, value: Tensor):
        """
        Atualizar cache com novos K/V para uma camada específica.
        
        Args:
            layer_idx: Índice da camada
            key: Key tensor
            value: Value tensor
        """
        # Atualiza o cache com os novos valores
        self.update(key, value, start_pos=self.seq_len)


# Singleton global
_kv_cache_manager: Optional[KVCacheManager] = None


def get_kv_cache_manager(
    max_batch: int = 1,
    max_seq: int = 512,
    num_heads: int = 16,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    device: str = "cpu",
) -> KVCacheManager:
    """Obter ou criar KV cache manager singleton."""
    global _kv_cache_manager

    if _kv_cache_manager is None:
        _kv_cache_manager = KVCacheManager(
            max_batch=max_batch,
            max_seq=max_seq,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            device=device,
        )

    return _kv_cache_manager
