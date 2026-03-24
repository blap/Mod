"""
KV Cache Manager para Qwen3-0.6B

Implementação autocontida - importa apenas de core/engine/backend.py
"""

from typing import List, Optional, Tuple

from inference_pio.core.engine.backend import Tensor


class KVCacheManager:
    """
    Gerenciador de KV Cache para Qwen3-0.6B.
    
    Gerencia o cache de chaves e valores para atenção durante geração.
    
    Attributes:
        batch_size (int): Tamanho do batch
        max_seq_len (int): Comprimento máximo da sequência
        num_layers (int): Número de camadas
        num_kv_heads (int): Número de KV heads
        head_dim (int): Dimensão de cada head
        device (str): Dispositivo
        
    Example:
        >>> manager = KVCacheManager(batch_size=2, max_seq_len=512, 
        ...                          num_layers=4, num_kv_heads=8, head_dim=128)
        >>> cache = manager.get_cache(layer_idx=0)
    """
    
    def __init__(self, batch_size: int, max_seq_len: int, num_layers: int,
                 num_kv_heads: int, head_dim: int, device: str = "cpu"):
        """
        Inicializa KVCacheManager.
        
        Args:
            batch_size: Tamanho do batch
            max_seq_len: Comprimento máximo da sequência
            num_layers: Número de camadas
            num_kv_heads: Número de KV heads
            head_dim: Dimensão de cada head
            device: Dispositivo
        """
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.device = device
        
        # Inicializar caches
        self._k_caches: List[Tensor] = []
        self._v_caches: List[Tensor] = []
        self._initialized = False
        
        self._initialize()
    
    def _initialize(self):
        """Inicializa os caches K e V."""
        self._k_caches = []
        self._v_caches = []
        
        for _ in range(self.num_layers):
            k_cache = Tensor(
                [self.batch_size, self.max_seq_len, self.num_kv_heads, self.head_dim],
                device=self.device
            )
            k_cache.fill(0.0)
            self._k_caches.append(k_cache)
            
            v_cache = Tensor(
                [self.batch_size, self.max_seq_len, self.num_kv_heads, self.head_dim],
                device=self.device
            )
            v_cache.fill(0.0)
            self._v_caches.append(v_cache)
        
        self._initialized = True
    
    def get_cache(self, layer_idx: int) -> Optional[Tuple[Tensor, Tensor]]:
        """
        Obtém cache K e V para uma camada específica.
        
        Args:
            layer_idx: Índice da camada
            
        Returns:
            Tuple[Tensor, Tensor] ou None se não inicializado
        """
        if not self._initialized:
            return None
        
        if layer_idx < 0 or layer_idx >= self.num_layers:
            raise ValueError(f"Invalid layer index: {layer_idx}")
        
        return (self._k_caches[layer_idx], self._v_caches[layer_idx])
    
    def get_all_caches(self) -> List[Tuple[Tensor, Tensor]]:
        """
        Obtém todos os caches.
        
        Returns:
            List[Tuple[Tensor, Tensor]]: Lista de (k_cache, v_cache) por camada
        """
        if not self._initialized:
            return []
        
        return list(zip(self._k_caches, self._v_caches))
    
    def update_cache(self, layer_idx: int, k: Tensor, v: Tensor, 
                     cache_position: int) -> None:
        """
        Atualiza cache com novos K e V.
        
        Args:
            layer_idx: Índice da camada
            k: Novo tensor K [batch, seq, num_kv_heads, head_dim]
            v: Novo tensor V [batch, seq, num_kv_heads, head_dim]
            cache_position: Posição atual no cache
        """
        if not self._initialized:
            raise RuntimeError("Cache not initialized")
        
        if layer_idx < 0 or layer_idx >= self.num_layers:
            raise ValueError(f"Invalid layer index: {layer_idx}")
        
        k_cache = self._k_caches[layer_idx]
        v_cache = self._v_caches[layer_idx]
        
        # Atualizar slice do cache (simplificado)
        start_indices = [0, cache_position, 0, 0]
        k_cache.set_slice(k, start_indices)
        v_cache.set_slice(v, start_indices)
    
    def clear(self) -> None:
        """Limpa todos os caches."""
        for k_cache in self._k_caches:
            k_cache.fill(0.0)
        for v_cache in self._v_caches:
            v_cache.fill(0.0)
    
    def reset(self, new_batch_size: Optional[int] = None,
              new_max_seq_len: Optional[int] = None) -> None:
        """
        Reseta o gerenciador com novos parâmetros.
        
        Args:
            new_batch_size: Novo batch size (opcional)
            new_max_seq_len: Novo max seq len (opcional)
        """
        if new_batch_size is not None:
            self.batch_size = new_batch_size
        if new_max_seq_len is not None:
            self.max_seq_len = new_max_seq_len
        
        self._initialize()
    
    @property
    def is_initialized(self) -> bool:
        """Verifica se o cache está inicializado."""
        return self._initialized
    
    def get_memory_usage(self) -> dict:
        """
        Obtém uso de memória do cache.
        
        Returns:
            dict: Informações de memória
        """
        elements_per_cache = (
            self.batch_size * self.max_seq_len * 
            self.num_kv_heads * self.head_dim
        )
        total_elements = elements_per_cache * self.num_layers * 2  # K e V
        
        return {
            "batch_size": self.batch_size,
            "max_seq_len": self.max_seq_len,
            "num_layers": self.num_layers,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "total_elements": total_elements,
            "memory_bytes": total_elements * 4,  # float32 = 4 bytes
            "memory_mb": (total_elements * 4) / (1024 * 1024)
        }
