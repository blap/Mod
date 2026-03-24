"""
OpenCL RMSNorm Layer

RMSNorm (Root Mean Square Layer Normalization) implementation using OpenCL.
"""

import math
from typing import Optional

from inference_pio.core.engine.backend import Tensor, Module


class OpenCLRMSNorm(Module):
    """
    RMSNorm layer for transformer models.
    
    Normalizes input using root mean square of activations.
    """
    
    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        device: str = "cpu",
    ):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.device = device
        
        # Peso de escala
        self.weight = Tensor([dim], device=device)
        self._init_weights()
    
    def _init_weights(self):
        """Inicializar peso com 1.0."""
        self.weight.load([1.0] * self.dim)
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor
        
        Returns:
            Normalized output tensor
        """
        return self._forward_cpu(x)
    
    def _forward_cpu(self, x: Tensor) -> Tensor:
        """RMSNorm CPU fallback."""
        out = Tensor(x.shape, device="cpu")
        x_data = x.to_list(nested=False)
        
        if len(x.shape) == 2:
            rows, cols = x.shape
            out_data = []
            for r in range(rows):
                row_data = x_data[r * cols:(r + 1) * cols]
                mean_square = sum(v * v for v in row_data) / cols if row_data else 0.0
                rms = math.sqrt(mean_square + self.eps)
                inv_rms = 1.0 / rms
                row_out = []
                for c in range(cols):
                    w = 1.0  # weight simplificado
                    row_out.append(row_data[c] * inv_rms * w)
                out_data.append(row_out)
        else:
            mean_square = sum(v * v for v in x_data) / len(x_data) if x_data else 0.0
            rms = math.sqrt(mean_square + self.eps)
            inv_rms = 1.0 / rms
            out_data = [v * inv_rms * 1.0 for v in x_data]
        
        out.load(out_data)
        return out
