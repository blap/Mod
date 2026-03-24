"""
SwiGLU Kernel - Implementação Python/C++

SwiGLU(x, gate) = silu(x) * gate
onde silu(x) = x / (1 + exp(-x))
"""

import math
from typing import List


def swiglu_forward(x: List[float], gate: List[float]) -> List[float]:
    """
    Aplica SwiGLU activation: silu(x) * gate.
    
    Args:
        x: Input tensor como lista
        gate: Gate tensor como lista
        
    Returns:
        List[float]: Resultado de SwiGLU
        
    Raises:
        ValueError: Se tamanhos não coincidirem
    """
    if len(x) != len(gate):
        raise ValueError(f"x and gate must have same size, got {len(x)} and {len(gate)}")
    
    if len(x) == 0:
        return []
    
    result = []
    for x_val, gate_val in zip(x, gate):
        # silu(x) = x / (1 + exp(-x))
        # Otimização: para x < -20, silu(x) ≈ 0
        # Para x > 20, silu(x) ≈ x
        if x_val < -20:
            silu_x = 0.0
        elif x_val > 20:
            silu_x = x_val
        else:
            silu_x = x_val / (1.0 + math.exp(-x_val))
        
        result.append(silu_x * gate_val)
    
    return result


# Placeholder para implementação C++
def swiglu_forward_cpp(x: List[float], gate: List[float]) -> List[float]:
    """
    SwiGLU forward usando kernel C++ (quando disponível).
    
    Atualmente fallback para Python.
    """
    return swiglu_forward(x, gate)


__all__ = ["swiglu_forward"]
