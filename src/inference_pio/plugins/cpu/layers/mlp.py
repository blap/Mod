"""
CPUMlpLayer - Camada MLP (Multi-Layer Perceptron) para CPU

Implementa:
- Projeção para dimensão intermediária
- Ativação (SiLU, GELU, SwiGLU)
- Projeção de volta para dimensão hidden

Autocontido: Zero imports de plugins/common/
"""

import ctypes
import math
from typing import Optional

from ....core.engine.backend import Linear, Module, SiLU, GELU, Tensor


class CPUMlpLayer(Module):
    """
    Camada MLP (Multi-Layer Perceptron) otimizada para CPU.

    Implementa:
    - Projeção para dimensão intermediária
    - Ativação (SiLU, GELU, SwiGLU)
    - Projeção de volta para dimensão hidden

    Args:
        hidden_size: Dimensão hidden
        intermediate_size: Dimensão intermediária
        hidden_activation: Ativação ("silu", "gelu", "swiglu")
        lib: Biblioteca C++ opcional
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_activation: str = "silu",
        lib: Optional[ctypes.CDLL] = None
    ):
        """Inicializa camada MLP."""
        super().__init__()

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.hidden_activation = hidden_activation
        self._lib = lib

        # Criar pesos
        # Gate projection (para SwiGLU) ou fc1 (para SiLU/GELU)
        if hidden_activation == "swiglu":
            self.gate_proj = Linear(hidden_size, intermediate_size, bias=False)
            self.up_proj = Linear(hidden_size, intermediate_size, bias=False)
        else:
            self.fc1 = Linear(hidden_size, intermediate_size, bias=False)

        # Down projection
        self.fc2 = Linear(intermediate_size, hidden_size, bias=False)

        # Ativação
        if hidden_activation == "gelu":
            self.act = GELU()
        elif hidden_activation == "swiglu":
            self.act = None  # SwiGLU tem ativação embutida
        else:  # silu
            self.act = SiLU()

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass do MLP.

        Args:
            x: Input tensor

        Returns:
            Tensor: Output tensor
        """
        if self.hidden_activation == "swiglu":
            # SwiGLU: silu(gate) * up
            gate = self.gate_proj(x)
            up = self.up_proj(x)

            # Aplicar SwiGLU
            if self._lib and hasattr(self._lib, 'swiglu_forward'):
                # Usar kernel C++
                result = self._swiglu_cpp(gate, up)
            else:
                # Fallback Python
                result = self._swiglu_python(gate, up)

            return self.fc2(result)
        else:
            # SiLU ou GELU
            x = self.fc1(x)
            if self.act:
                x = self.act(x)
            return self.fc2(x)

    def _swiglu_python(self, gate: Tensor, up: Tensor) -> Tensor:
        """
        Implementação Python de SwiGLU.

        SwiGLU(x) = silu(gate) * up
        onde silu(x) = x / (1 + exp(-x))
        """
        # Aplicar SiLU no gate - usar lista plana para evitar erro de multiplicação
        gate_data = gate.to_list(nested=False)
        silu_gate = []
        for x_val in gate_data:
            # Otimização: para x < -20, silu(x) ≈ 0
            # Para x > 20, silu(x) ≈ x
            if x_val < -20:
                silu_x = 0.0
            elif x_val > 20:
                silu_x = x_val
            else:
                silu_x = x_val / (1.0 + math.exp(-x_val))
            silu_gate.append(silu_x)

        # Multiplicar por up - usar lista plana
        up_data = up.to_list(nested=False)
        result_data = [s * u for s, u in zip(silu_gate, up_data)]

        result = Tensor(up.shape, device=up.device)
        result.load(result_data)

        return result

    def _swiglu_cpp(self, gate: Tensor, up: Tensor) -> Tensor:
        """
        Implementação C++ de SwiGLU.

        Nota: Implementação quando DLL estiver disponível.
        Atualmente fallback para Python.
        """
        return self._swiglu_python(gate, up)

    def extra_repr(self) -> str:
        """Representação string da camada."""
        return (
            f"hidden_size={self.hidden_size}, "
            f"intermediate_size={self.intermediate_size}, "
            f"activation={self.hidden_activation}"
        )
