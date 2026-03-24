"""
Qwen3 RMSNorm Layer

Implementação autocontida - importa apenas de core/engine/backend.py
Usa C++ RMSNorm com fallback Python (implementado no backend.py)
"""

from typing import Optional

from inference_pio.core.engine.backend import Module, Tensor


class Qwen3RMSNorm(Module):
    """
    RMS Normalization para Qwen3-0.6B.
    
    Normaliza usando RMS (Root Mean Square) com peso de escala.
    
    Attributes:
        weight (Tensor): Peso de escala [dim]
        eps (float): Epsilon para estabilidade numérica
        
    Example:
        >>> norm = Qwen3RMSNorm(64)
        >>> x = Tensor([2, 64])
        >>> output = norm(x)
    """
    
    def __init__(self, dim: int, eps: float = 1e-6, device: str = "cpu",
                 skip_init: bool = False):
        """
        Inicializa Qwen3RMSNorm.
        
        Args:
            dim: Dimensão do embedding
            eps: Epsilon para estabilidade numérica
            device: Dispositivo ('cpu', 'cuda:0', etc.)
            skip_init: Se True, não inicializa pesos
        """
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.device = device
        
        # Criar peso de escala
        self.weight = Tensor([dim], device=device)
        if not skip_init:
            self.weight.fill(1.0)
        self.register_parameter("weight", self.weight)
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass - aplica RMSNorm.
        
        Args:
            x: Tensor de entrada
            
        Returns:
            Tensor: Tensor normalizado
        """
        return x.rms_norm(self.weight, self.eps)
    
    def extra_repr(self) -> str:
        """Representação extra para debug."""
        return f"dim={self.dim}, eps={self.eps}"
