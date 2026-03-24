"""
Qwen3 MLP Layer

Implementação autocontida - importa apenas de core/engine/backend.py
Usa SwiGLU com implementação interna em Python puro.
"""

import math
from typing import List

from inference_pio.core.engine.backend import Linear, Module, SiLU, Tensor


def swiglu_forward(x: List[float], gate: List[float]) -> List[float]:
    """
    Aplica SwiGLU activation: silu(x) * gate.
    onde silu(x) = x / (1 + exp(-x))

    Implementação em Python puro sem dependências externas.

    Args:
        x: Input tensor (flat list)
        gate: Gate tensor (flat list)

    Returns:
        List[float]: Resultado SwiGLU
    """
    if len(x) != len(gate):
        raise ValueError(f"x and gate must have same size")

    result = []
    for x_val, gate_val in zip(x, gate):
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


class Qwen3MLP(Module):
    """
    MLP (Multi-Layer Perceptron) para Qwen3-0.6B.

    Usa arquitetura SwiGLU: gate_proj * silu(gate_proj) * up_proj

    Attributes:
        gate_proj (Linear): Projeção para gate
        up_proj (Linear): Projeção para up
        down_proj (Linear): Projeção de saída
        hidden_size (int): Tamanho do hidden state
        intermediate_size (int): Tamanho do intermediate layer

    Example:
        >>> mlp = Qwen3MLP(hidden_size=1024, intermediate_size=3072)
        >>> x = Tensor([2, 1024])
        >>> output = mlp(x)
    """

    def __init__(self, hidden_size: int, intermediate_size: int,
                 hidden_act: str = "silu", device: str = "cpu",
                 skip_init: bool = False):
        """
        Inicializa Qwen3MLP.

        Args:
            hidden_size: Tamanho do hidden state
            intermediate_size: Tamanho do intermediate layer
            hidden_act: Função de ativação ('silu', 'gelu')
            device: Dispositivo
            skip_init: Se True, não inicializa pesos
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.device = device

        # Projeções
        self.gate_proj = Linear(hidden_size, intermediate_size, bias=False,
                                device=device, skip_init=skip_init)
        self.up_proj = Linear(hidden_size, intermediate_size, bias=False,
                              device=device, skip_init=skip_init)
        self.down_proj = Linear(intermediate_size, hidden_size, bias=False,
                                device=device, skip_init=skip_init)

        # Ativação
        self.act = SiLU() if hidden_act == "silu" else None

        # Registrar sub-módulos
        self._modules["gate_proj"] = self.gate_proj
        self._modules["up_proj"] = self.up_proj
        self._modules["down_proj"] = self.down_proj

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass - aplica SwiGLU com implementação interna Python.

        Args:
            x: Tensor de entrada [batch, seq, hidden_size]

        Returns:
            Tensor: Tensor de saída [batch, seq, hidden_size]
        """
        # Gate e Up projections
        gate = self.gate_proj(x)
        up = self.up_proj(x)

        # SwiGLU: gate * silu(gate) * up
        if self.act:
            gate_act = self.act(gate)
        else:
            gate_act = gate.silu()

        # Multiplicar gate ativado com up
        fused = gate_act.mul(up)

        # Down projection
        return self.down_proj(fused)

    def extra_repr(self) -> str:
        """Representação extra para debug."""
        return (f"hidden_size={self.hidden_size}, "
                f"intermediate_size={self.intermediate_size}, "
                f"hidden_act={self.hidden_act}")
