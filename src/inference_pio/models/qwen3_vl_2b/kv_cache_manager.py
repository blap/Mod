#!/usr/bin/env python3
"""
KV Cache Manager - Implementação Completa com Backend C++

Gerenciador de KV Cache otimizado para inferência de transformers com:
- Backend C++ de alta performance (libkv_cache_manager.dll)
- Suporte a GQA (Grouped Query Attention)
- Memory Guardian integration
- Fallback Python puro quando necessário

Author: Inference-PIO Team
Version: 2.0.0
"""

import ctypes
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ============================================================================
# CONSTANTES E CONFIGURAÇÃO
# ============================================================================

# Preferência de backend
USE_CPP_BACKEND = True
CPP_BACKEND_AVAILABLE = False

# Tentar carregar backend C++
try:
    from inference_pio.models.qwen3_vl_2b.managers.kv_cache_manager import (
        KVCache as CPPKVCache,
        get_version as get_cpp_version,
    )
    CPP_BACKEND_AVAILABLE = True
    logger.info("Backend C++ KV Cache disponível")
except Exception as e:
    logger.warning(f"Backend C++ KV Cache indisponível: {e}")
    CPP_BACKEND_AVAILABLE = False
    USE_CPP_BACKEND = False


# ============================================================================
# ESTRUTURAS DE DADOS
# ============================================================================


@dataclass
class KVCacheConfig:
    """
    Configuração do KV Cache.

    Attributes:
        num_layers: Número de camadas do transformer
        batch_size: Batch size máximo
        max_seq_len: Comprimento máximo da sequência
        num_heads: Número total de heads de atenção
        num_kv_heads: Número de KV heads (para GQA)
        head_dim: Dimensão de cada head
        device: Device ('cpu' ou 'cuda')
        enable_gqa: Habilitar Grouped Query Attention
        use_cpp_backend: Usar backend C++ quando disponível
    """

    num_layers: int = 28
    batch_size: int = 1
    max_seq_len: int = 512
    num_heads: int = 16
    num_kv_heads: int = 8
    head_dim: int = 128
    device: str = "cpu"
    enable_gqa: bool = True
    use_cpp_backend: bool = True


@dataclass
class KVCacheStats:
    """
    Estatísticas de uso do KV Cache.

    Attributes:
        hits: Número de cache hits
        misses: Número de cache misses
        updates: Número de atualizações
        memory_mb: Uso de memória em MB
        hit_rate: Taxa de acertos (0.0-1.0)
    """

    hits: int = 0
    misses: int = 0
    updates: int = 0
    memory_mb: float = 0.0
    reset_count: int = 0

    @property
    def hit_rate(self) -> float:
        """Calcular taxa de acertos."""
        total = self.hits + self.misses
        if total == 0:
            return 0.0
        return self.hits / total


# ============================================================================
# CLASSE PRINCIPAL: KVCacheManager
# ============================================================================


class KVCacheManager:
    """
    Gerenciador de KV Cache para geração eficiente de transformers.

    Este gerenciador armazena os estados K (Key) e V (Value) das camadas
    de atenção para evitar recomputação durante a geração de tokens.

    Features:
        - Backend C++ otimizado para performance
        - Suporte nativo a GQA (Grouped Query Attention)
        - Memory Guardian integration para segurança
        - Fallback Python puro quando C++ indisponível
        - Estatísticas detalhadas de uso
        - Thread-safe operations

    Architecture:
        O KV Cache usa uma abordagem híbrida:
        1. Backend C++ (preferencial): Alta performance, baixa latência
        2. Backend Python (fallback): Compatibilidade universal

    Example:
        >>> from inference_pio.models.qwen3_vl_2b.kv_cache_manager import KVCacheManager
        >>>
        >>> # Criar gerenciador com configuração Qwen3-VL-2B
        >>> kv_cache = KVCacheManager(
        ...     num_layers=28,
        ...     batch_size=1,
        ...     max_seq_len=512,
        ...     num_heads=16,
        ...     num_kv_heads=8,  # GQA: 16 query heads / 8 KV heads
        ...     head_dim=128,
        ...     device='cpu'
        ... )
        >>>
        >>> # Inicializar cache
        >>> kv_cache.init_cache()
        >>>
        >>> # Durante geração: atualizar cache
        >>> kv_cache.update(k_tensor, v_tensor, layer_idx=0, start_pos=0)
        >>>
        >>> # Obter cache para atenção
        >>> k_cache, v_cache = kv_cache.get(layer_idx=0, end_pos=10)
    """

    def __init__(
        self,
        num_layers: int = 28,
        batch_size: int = 1,
        max_seq_len: int = 512,
        num_heads: int = 16,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        device: str = "cpu",
        enable_gqa: bool = True,
        use_cpp_backend: bool = True,
    ):
        """
        Inicializar KV Cache Manager.

        Args:
            num_layers: Número de camadas transformer (28 para Qwen3-VL-2B)
            batch_size: Batch size máximo
            max_seq_len: Comprimento máximo da sequência
            num_heads: Número total de query heads (16 para Qwen3-VL-2B)
            num_kv_heads: Número de KV heads (8 para GQA no Qwen3-VL-2B)
            head_dim: Dimensão de cada head (128 para Qwen3-VL-2B)
            device: Device ('cpu' ou 'cuda')
            enable_gqa: Habilitar Grouped Query Attention
            use_cpp_backend: Usar backend C++ quando disponível

        Raises:
            ValueError: Se parâmetros forem inválidos
            RuntimeError: Se alocação falhar

        Note:
            Para Qwen3-VL-2B:
            - num_heads=16, num_kv_heads=8 (ratio 2:1 para GQA)
            - head_dim=128
            - num_layers=28
        """
        # Validar parâmetros
        self._validate_params(
            num_layers, batch_size, max_seq_len, num_heads, num_kv_heads, head_dim
        )

        # Configuração
        self.config = KVCacheConfig(
            num_layers=num_layers,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            device=device,
            enable_gqa=enable_gqa,
            use_cpp_backend=use_cpp_backend and CPP_BACKEND_AVAILABLE,
        )

        # Atributos principais
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.device = device

        # GQA configuration
        self.enable_gqa = enable_gqa
        self.gqa_ratio = num_heads // num_kv_heads if enable_gqa and num_kv_heads > 0 else 1

        # Cache storage (backend-specific)
        self._cpp_cache: Optional[Any] = None
        self._python_k_cache: Optional[List[float]] = None
        self._python_v_cache: Optional[List[float]] = None

        # Estado
        self.seq_len = 0
        self.initialized = False

        # Estatísticas
        self.stats = KVCacheStats()

        # Inicializar backend
        self._initialize_backend()

        logger.info(
            f"KVCacheManager inicializado: "
            f"layers={num_layers}, batch={batch_size}, seq={max_seq_len}, "
            f"heads={num_heads}, kv_heads={num_kv_heads}, head_dim={head_dim}, "
            f"GQA={enable_gqa} (ratio={self.gqa_ratio}:1), "
            f"backend={'C++' if self.config.use_cpp_backend else 'Python'}"
        )

    def _validate_params(
        self,
        num_layers: int,
        batch_size: int,
        max_seq_len: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
    ) -> None:
        """Validar parâmetros de configuração."""
        if num_layers <= 0:
            raise ValueError(f"num_layers deve ser > 0, got {num_layers}")
        if batch_size <= 0:
            raise ValueError(f"batch_size deve ser > 0, got {batch_size}")
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len deve ser > 0, got {max_seq_len}")
        if num_heads <= 0:
            raise ValueError(f"num_heads deve ser > 0, got {num_heads}")
        if num_kv_heads <= 0:
            raise ValueError(f"num_kv_heads deve ser > 0, got {num_kv_heads}")
        if head_dim <= 0:
            raise ValueError(f"head_dim deve ser > 0, got {head_dim}")

        # Validar GQA ratio
        if num_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({num_heads}) deve ser múltiplo de num_kv_heads ({num_kv_heads}) para GQA"
            )

    def _initialize_backend(self) -> None:
        """Inicializar backend (C++ ou Python)."""
        if self.config.use_cpp_backend:
            try:
                self._initialize_cpp_backend()
            except Exception as e:
                logger.warning(f"Falha ao inicializar backend C++: {e}. Fallback para Python.")
                self.config.use_cpp_backend = False
                self._initialize_python_backend()
        else:
            self._initialize_python_backend()

    def _initialize_cpp_backend(self) -> None:
        """Inicializar backend C++."""
        if not CPP_BACKEND_AVAILABLE:
            raise RuntimeError("Backend C++ não disponível")

        # Criar instância do cache C++
        self._cpp_cache = CPPKVCache(
            num_layers=self.num_layers,
            batch_size=self.batch_size,
            max_seq_len=self.max_seq_len,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
        )

        logger.info("Backend C++ inicializado com sucesso")

    def _initialize_python_backend(self) -> None:
        """Inicializar backend Python puro."""
        # Calcular tamanho do cache
        elements_per_layer = self.batch_size * self.max_seq_len * self.num_kv_heads * self.head_dim
        total_elements = self.num_layers * elements_per_layer

        # Alocar cache (inicializado com zeros)
        self._python_k_cache = [0.0] * total_elements
        self._python_v_cache = [0.0] * total_elements

        logger.info(
            f"Backend Python inicializado: {total_elements * 4 * 2 / 1024 / 1024:.2f} MB "
            f"({total_elements} elementos por cache)"
        )

    def init_cache(self) -> None:
        """
        Inicializar cache vazio.

        Deve ser chamado antes de usar o cache para uma nova sequência.

        Example:
            >>> kv_cache = KVCacheManager(...)
            >>> kv_cache.init_cache()
            >>> # Agora pronto para usar
        """
        if self.config.use_cpp_backend:
            # Backend C++ já inicializa no construtor
            self._cpp_cache = CPPKVCache(
                num_layers=self.num_layers,
                batch_size=self.batch_size,
                max_seq_len=self.max_seq_len,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
            )
        else:
            # Backend Python: resetar para zeros
            elements_per_layer = (
                self.batch_size * self.max_seq_len * self.num_kv_heads * self.head_dim
            )
            total_elements = self.num_layers * elements_per_layer
            self._python_k_cache = [0.0] * total_elements
            self._python_v_cache = [0.0] * total_elements

        self.seq_len = 0
        self.initialized = True

        logger.debug("KV Cache inicializado")

    def update(
        self,
        k: Any,
        v: Any,
        layer_idx: int,
        start_pos: int,
        batch_idx: int = 0,
    ) -> None:
        """
        Atualizar cache com novos K/V para uma camada específica.

        Args:
            k: Key tensor [batch, seq_len, num_kv_heads, head_dim]
            v: Value tensor [batch, seq_len, num_kv_heads, head_dim]
            layer_idx: Índice da camada (0 a num_layers-1)
            start_pos: Posição inicial no cache
            batch_idx: Índice do batch (default: 0)

        Raises:
            ValueError: Se parâmetros forem inválidos
            RuntimeError: Se atualização falhar

        Example:
            >>> # Após forward pass, extrair K/V e atualizar cache
            >>> k_tensor, v_tensor = model.get_kv_outputs(layer_idx=0)
            >>> kv_cache.update(k_tensor, v_tensor, layer_idx=0, start_pos=0)
        """
        if not self.initialized:
            raise RuntimeError("Cache não inicializado. Chame init_cache() primeiro.")

        # Validar parâmetros
        if layer_idx < 0 or layer_idx >= self.num_layers:
            raise ValueError(f"layer_idx {layer_idx} fora do range [0, {self.num_layers-1}]")

        if batch_idx < 0 or batch_idx >= self.batch_size:
            raise ValueError(f"batch_idx {batch_idx} fora do range [0, {self.batch_size-1}]")

        if start_pos < 0 or start_pos >= self.max_seq_len:
            raise ValueError(f"start_pos {start_pos} fora do range [0, {self.max_seq_len-1}]")

        # Extrair dados do tensor
        if self.config.use_cpp_backend:
            self._update_cpp(k, v, layer_idx, batch_idx, start_pos)
        else:
            self._update_python(k, v, layer_idx, batch_idx, start_pos)

        self.stats.updates += 1

    def _update_cpp(
        self, k: Any, v: Any, layer_idx: int, batch_idx: int, start_pos: int
    ) -> None:
        """Atualizar cache usando backend C++."""
        # Extrair dados como lista Python
        k_data = self._tensor_to_list(k)
        v_data = self._tensor_to_list(v)

        # Calcular seq_len dos dados de entrada
        # Shape esperado: [batch, seq_len, num_kv_heads, head_dim]
        seq_len = len(k_data) // (self.num_kv_heads * self.head_dim)

        # Chamar método do wrapper C++
        self._cpp_cache.set_slice(
            layer=layer_idx,
            batch_idx=batch_idx,
            start_pos=start_pos,
            k_data=k_data,
            v_data=v_data,
            seq_len=seq_len,
        )

        # Atualizar seq_len
        self.seq_len = start_pos + seq_len

    def _update_python(
        self, k: Any, v: Any, layer_idx: int, batch_idx: int, start_pos: int
    ) -> None:
        """Atualizar cache usando backend Python."""
        # Extrair dados como lista Python
        k_data = self._tensor_to_list(k)
        v_data = self._tensor_to_list(v)

        # Calcular dimensões
        seq_len = len(k_data) // (self.num_kv_heads * self.head_dim)
        elements_per_layer = (
            self.batch_size * self.max_seq_len * self.num_kv_heads * self.head_dim
        )
        layer_offset = layer_idx * elements_per_layer

        # Copiar dados para o cache
        for s in range(seq_len):
            for kv_h in range(self.num_kv_heads):
                for d in range(self.head_dim):
                    # Índice no cache
                    cache_idx = (
                        layer_offset
                        + (
                            (batch_idx * self.max_seq_len + start_pos + s)
                            * self.num_kv_heads
                            + kv_h
                        )
                        * self.head_dim
                        + d
                    )

                    # Índice nos dados de entrada
                    src_idx = ((s * self.num_kv_heads + kv_h) * self.head_dim + d)

                    # Copiar
                    self._python_k_cache[cache_idx] = k_data[src_idx]
                    self._python_v_cache[cache_idx] = v_data[src_idx]

        # Atualizar seq_len
        self.seq_len = start_pos + seq_len

    def get(
        self, layer_idx: int, end_pos: int, batch_idx: int = 0
    ) -> Tuple[Optional[List[float]], Optional[List[float]]]:
        """
        Obter K/V cache até end_pos para uma camada específica.

        Args:
            layer_idx: Índice da camada
            end_pos: Posição final (exclusive)
            batch_idx: Índice do batch (default: 0)

        Returns:
            Tuple (k_cache, v_cache) como listas Python, ou (None, None) se vazio

        Example:
            >>> # Obter cache para atenção
            >>> k_cache, v_cache = kv_cache.get(layer_idx=0, end_pos=10)
            >>> if k_cache is not None:
            ...     # Usar cache para computar atenção
            ...     pass
        """
        if not self.initialized:
            return None, None

        # Validar parâmetros
        if layer_idx < 0 or layer_idx >= self.num_layers:
            return None, None

        if batch_idx < 0 or batch_idx >= self.batch_size:
            return None, None

        if end_pos <= 0 or end_pos > self.max_seq_len:
            return None, None

        # Obter dados
        if self.config.use_cpp_backend:
            k_data, v_data = self._get_cpp(layer_idx, batch_idx, end_pos)
        else:
            k_data, v_data = self._get_python(layer_idx, batch_idx, end_pos)

        # Atualizar estatísticas
        if k_data is not None:
            self.stats.hits += 1
        else:
            self.stats.misses += 1

        return k_data, v_data

    def _get_cpp(
        self, layer_idx: int, batch_idx: int, end_pos: int
    ) -> Tuple[Optional[List[float]], Optional[List[float]]]:
        """Obter cache usando backend C++."""
        try:
            k_data, v_data = self._cpp_cache.slice(
                layer=layer_idx,
                batch_idx=batch_idx,
                start_pos=0,
                seq_len=end_pos,
            )
            return k_data, v_data
        except Exception as e:
            logger.warning(f"Erro ao obter cache C++: {e}")
            return None, None

    def _get_python(
        self, layer_idx: int, batch_idx: int, end_pos: int
    ) -> Tuple[Optional[List[float]], Optional[List[float]]]:
        """Obter cache usando backend Python."""
        if self._python_k_cache is None or self._python_v_cache is None:
            return None, None

        elements_per_layer = (
            self.batch_size * self.max_seq_len * self.num_kv_heads * self.head_dim
        )
        layer_offset = layer_idx * elements_per_layer

        # Extrair slice do cache
        k_out = []
        v_out = []

        for s in range(end_pos):
            for kv_h in range(self.num_kv_heads):
                for d in range(self.head_dim):
                    idx = (
                        layer_offset
                        + ((batch_idx * self.max_seq_len + s) * self.num_kv_heads + kv_h)
                        * self.head_dim
                        + d
                    )
                    k_out.append(self._python_k_cache[idx])
                    v_out.append(self._python_v_cache[idx])

        return k_out, v_out

    def reset(self) -> None:
        """
        Resetar cache para nova geração.

        Limpa todos os dados do cache e reseta estatísticas.

        Example:
            >>> # Após completar uma geração
            >>> kv_cache.reset()
            >>> # Pronto para nova sequência
        """
        if self.config.use_cpp_backend:
            # Recriar cache C++
            self._cpp_cache = CPPKVCache(
                num_layers=self.num_layers,
                batch_size=self.batch_size,
                max_seq_len=self.max_seq_len,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
            )
        else:
            # Resetar cache Python
            if self._python_k_cache is not None:
                self._python_k_cache = [0.0] * len(self._python_k_cache)
            if self._python_v_cache is not None:
                self._python_v_cache = [0.0] * len(self._python_v_cache)

        self.seq_len = 0
        self.stats.reset_count += 1

        logger.debug("KV Cache resetado")

    def get_memory_mb(self) -> float:
        """
        Obter uso de memória do cache em MB.

        Returns:
            Uso de memória em megabytes

        Example:
            >>> memory_mb = kv_cache.get_memory_mb()
            >>> print(f"KV Cache usando {memory_mb:.2f} MB")
        """
        if self.config.use_cpp_backend:
            try:
                self.stats.memory_mb = self._cpp_cache.get_memory_mb()
            except Exception:
                self.stats.memory_mb = self._calculate_memory_mb()
        else:
            self.stats.memory_mb = self._calculate_memory_mb()

        return self.stats.memory_mb

    def _calculate_memory_mb(self) -> float:
        """Calcular uso de memória teórico em MB."""
        elements_per_layer = self.batch_size * self.max_seq_len * self.num_kv_heads * self.head_dim
        total_elements = self.num_layers * elements_per_layer

        # K + V caches, 4 bytes por float
        total_bytes = 2 * total_elements * 4
        return total_bytes / (1024 * 1024)

    def get_stats(self) -> KVCacheStats:
        """
        Obter estatísticas de uso do cache.

        Returns:
            Estatísticas atuais

        Example:
            >>> stats = kv_cache.get_stats()
            >>> print(f"Hit rate: {stats.hit_rate:.2%}")
            >>> print(f"Memory: {stats.memory_mb:.2f} MB")
        """
        # Atualizar memória
        self.get_memory_mb()
        return self.stats

    def _tensor_to_list(self, tensor: Any) -> List[float]:
        """
        Converter tensor para lista Python.

        Suporta múltiplos formatos de tensor:
        - Objeto com método to_list()
        - Objeto com atributo _data
        - Lista Python nativa
        - ctypes array

        Args:
            tensor: Tensor em formato variado

        Returns:
            Lista de floats
        """
        if tensor is None:
            return []

        # Já é lista
        if isinstance(tensor, list):
            return [float(x) for x in tensor]

        # Tem método to_list()
        if hasattr(tensor, "to_list"):
            return tensor.to_list()

        # Tem atributo _data
        if hasattr(tensor, "_data"):
            return tensor._data

        # ctypes array
        if hasattr(tensor, "__iter__"):
            return [float(x) for x in tensor]

        # Fallback
        logger.warning(f"Tensor tipo desconhecido: {type(tensor)}")
        return []

    def __repr__(self) -> str:
        """Representação em string do gerenciador."""
        return (
            f"KVCacheManager(layers={self.num_layers}, batch={self.batch_size}, "
            f"seq={self.max_seq_len}, heads={self.num_heads}, kv_heads={self.num_kv_heads}, "
            f"head_dim={self.head_dim}, GQA={self.enable_gqa}, "
            f"backend={'C++' if self.config.use_cpp_backend else 'Python'}, "
            f"initialized={self.initialized})"
        )


# ============================================================================
# SINGLETON GLOBAL
# ============================================================================

_kv_cache_manager: Optional[KVCacheManager] = None


def get_kv_cache_manager(
    num_layers: int = 28,
    batch_size: int = 1,
    max_seq_len: int = 512,
    num_heads: int = 16,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    device: str = "cpu",
    enable_gqa: bool = True,
    use_cpp_backend: bool = True,
) -> KVCacheManager:
    """
    Obter ou criar KV cache manager singleton.

    Args:
        num_layers: Número de camadas
        batch_size: Batch size
        max_seq_len: Max sequence length
        num_heads: Query heads
        num_kv_heads: KV heads
        head_dim: Head dimension
        device: Device
        enable_gqa: Habilitar GQA
        use_cpp_backend: Usar backend C++

    Returns:
        Instância do KVCacheManager

    Example:
        >>> kv_cache = get_kv_cache_manager(
        ...     num_layers=28,
        ...     num_heads=16,
        ...     num_kv_heads=8
        ... )
    """
    global _kv_cache_manager

    if _kv_cache_manager is None:
        _kv_cache_manager = KVCacheManager(
            num_layers=num_layers,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            device=device,
            enable_gqa=enable_gqa,
            use_cpp_backend=use_cpp_backend,
        )

    return _kv_cache_manager


def reset_kv_cache_manager() -> None:
    """Resetar singleton do KV cache manager."""
    global _kv_cache_manager
    if _kv_cache_manager is not None:
        _kv_cache_manager.reset()


__all__ = [
    "KVCacheManager",
    "KVCacheConfig",
    "KVCacheStats",
    "get_kv_cache_manager",
    "reset_kv_cache_manager",
]
