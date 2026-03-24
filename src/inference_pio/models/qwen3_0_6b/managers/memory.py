"""
Memory Manager para Qwen3-0.6B

Implementação autocontida - importa apenas de core/engine/backend.py
"""

from typing import Dict, List, Optional

from inference_pio.core.engine.backend import Tensor


class MemoryManager:
    """Gerenciador de Memória para Qwen3-0.6B."""
    
    def __init__(self, device: str = "cpu", max_memory_mb: float = 512.0):
        self.device = device
        self.max_memory_mb = max_memory_mb
        self._allocated_tensors: Dict[str, Tensor] = {}
        self._allocated_memory: Dict[str, int] = {}
    
    def allocate(self, name: str, shape: List[int], 
                 dtype: str = "float32") -> Tensor:
        """Aloca um novo tensor."""
        if name in self._allocated_tensors:
            raise ValueError(f"Tensor '{name}' already allocated")
        
        elements = 1
        for dim in shape:
            elements *= dim
        
        bytes_per_element = 4 if dtype == "float32" else 2
        memory_bytes = elements * bytes_per_element
        memory_mb = memory_bytes / (1024 * 1024)
        
        current_usage = self.get_allocated_memory_mb()
        if current_usage + memory_mb > self.max_memory_mb:
            raise MemoryError(
                f"Insufficient memory. Required: {memory_mb:.2f}MB, "
                f"Available: {self.max_memory_mb - current_usage:.2f}MB"
            )
        
        tensor = Tensor(shape, device=self.device)
        tensor.fill(0.0)
        
        self._allocated_tensors[name] = tensor
        self._allocated_memory[name] = memory_bytes
        
        return tensor
    
    def free(self, name: str) -> bool:
        """Libera um tensor alocado."""
        if name not in self._allocated_tensors:
            return False
        
        del self._allocated_tensors[name]
        del self._allocated_memory[name]
        
        return True
    
    def get(self, name: str) -> Optional[Tensor]:
        """Obtém um tensor alocado."""
        return self._allocated_tensors.get(name)
    
    def free_all(self) -> int:
        """Libera todos os tensores."""
        count = len(self._allocated_tensors)
        self._allocated_tensors.clear()
        self._allocated_memory.clear()
        return count
    
    def get_allocated_memory_mb(self) -> float:
        """Obtém memória alocada em MB."""
        total_bytes = sum(self._allocated_memory.values())
        return total_bytes / (1024 * 1024)
    
    def get_available_memory_mb(self) -> float:
        """Obtém memória disponível em MB."""
        return self.max_memory_mb - self.get_allocated_memory_mb()
    
    def get_memory_stats(self) -> dict:
        """Obtém estatísticas de memória."""
        return {
            "device": self.device,
            "max_memory_mb": self.max_memory_mb,
            "allocated_memory_mb": self.get_allocated_memory_mb(),
            "available_memory_mb": self.get_available_memory_mb(),
            "num_tensors": len(self._allocated_tensors),
            "tensors": {
                name: {
                    "shape": tensor.shape,
                    "memory_mb": self._allocated_memory[name] / (1024 * 1024)
                }
                for name, tensor in self._allocated_tensors.items()
            }
        }
    
    def resize(self, name: str, new_shape: List[int]) -> Optional[Tensor]:
        """Redimensiona um tensor existente."""
        if name not in self._allocated_tensors:
            return None
        
        old_tensor = self._allocated_tensors[name]
        
        new_tensor = Tensor(new_shape, device=self.device)
        new_tensor.fill(0.0)
        
        # Copiar dados se possível (apenas se couberem)
        min_elements = min(old_tensor.size, new_tensor.size)
        old_data = old_tensor.to_list()[:min_elements]
        
        # Achatar dados se necessário
        if old_data and isinstance(old_data[0], list):
            flat_data = []
            for row in old_data:
                if isinstance(row, list):
                    flat_data.extend(row)
                else:
                    flat_data.append(row)
            old_data = flat_data
        
        # Carregar apenas se o tamanho bater
        if len(old_data) == new_tensor.size:
            new_tensor.load(old_data)
        # Caso contrário, mantém zerado
        
        self._allocated_tensors[name] = new_tensor
        
        elements = 1
        for dim in new_shape:
            elements *= dim
        self._allocated_memory[name] = elements * 4
        
        return new_tensor
    
    def contains(self, name: str) -> bool:
        """Verifica se um tensor está alocado."""
        return name in self._allocated_tensors
    
    def list_tensors(self) -> List[str]:
        """Lista todos os tensores alocados."""
        return list(self._allocated_tensors.keys())
