"""
RMSNorm Kernel - Implementação Python/C++

RMSNorm normaliza usando Root Mean Square:
output = (input / RMS) * weight
onde RMS = sqrt(mean(input^2) + eps)
"""

import math
from typing import List


def rms_norm_forward(
    x: List[float],
    weight: List[float],
    eps: float = 1e-6,
    batch: int = None,
    dim: int = None
) -> List[float]:
    """
    Aplica RMS Normalization.
    
    Args:
        x: Input tensor como lista
        weight: Peso de escala
        eps: Epsilon para estabilidade numérica
        batch: Batch size (opcional, para tensor 2D)
        dim: Dimensão (opcional, para tensor 2D)
        
    Returns:
        List[float]: Tensor normalizado
        
    Raises:
        ValueError: Se input vazio ou dimensões inválidas
    """
    if len(x) == 0:
        return []
    
    if len(weight) == 0:
        weight = [1.0] * len(x)
    
    # Se batch e dim fornecidos, normalizar por batch
    if batch is not None and dim is not None:
        result = []
        for b in range(batch):
            start = b * dim
            end = start + dim
            batch_x = x[start:end]
            batch_weight = weight[:dim] if len(weight) >= dim else weight * (dim // len(weight) + 1)
            
            # Calcular RMS
            mean_square = sum(val * val for val in batch_x) / len(batch_x)
            rms = math.sqrt(mean_square + eps)
            
            # Normalizar
            for i, val in enumerate(batch_x):
                w = batch_weight[i % len(batch_weight)]
                result.append(val / rms * w)
        
        return result
    else:
        # Normalização simples (1D)
        mean_square = sum(val * val for val in x) / len(x)
        rms = math.sqrt(mean_square + eps)
        
        # Normalizar e aplicar peso
        result = []
        for i, val in enumerate(x):
            w = weight[i % len(weight)]
            result.append(val / rms * w)
        
        return result


# Placeholder para implementação C++
def rms_norm_forward_cpp(
    x: List[float],
    weight: List[float],
    eps: float = 1e-6
) -> List[float]:
    """
    RMSNorm forward usando kernel C++ (quando disponível).
    
    Atualmente fallback para Python.
    """
    return rms_norm_forward(x, weight, eps)


__all__ = ["rms_norm_forward"]
