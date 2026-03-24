"""
CPURMSNorm - RMS Normalization para CPU

Normaliza usando Root Mean Square (RMS) em vez de mean/variance.

Autocontido: Zero imports de plugins/common/
"""

import ctypes
import math
from typing import Optional

from ....core.engine.backend import Module, Tensor


class CPURMSNorm(Module):
    """
    RMS Normalization otimizada para CPU.

    Normaliza usando Root Mean Square (RMS) em vez de mean/variance.

    Args:
        dim: Dimensão
        eps: Epsilon para estabilidade numérica
        lib: Biblioteca C++ opcional
    """

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        lib: Optional[ctypes.CDLL] = None
    ):
        """Inicializa RMSNorm."""
        super().__init__()

        self.dim = dim
        self.eps = eps
        self._lib = lib

        # Peso
        self.weight = Tensor([dim])
        self.weight.fill(1.0)
        self.register_parameter("weight", self.weight)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass do RMSNorm.

        Args:
            x: Input tensor

        Returns:
            Tensor: Tensor normalizado
        """
        if self._lib and hasattr(self._lib, 'rms_norm_forward'):
            # Usar kernel C++
            return self._rms_norm_cpp(x)
        else:
            # Fallback Python
            return self._rms_norm_python(x)

    def _rms_norm_python(self, x: Tensor) -> Tensor:
        """
        Implementação Python de RMSNorm.

        RMSNorm: output = (input / RMS) * weight
        onde RMS = sqrt(mean(input^2) + eps)
        """
        # Calcular RMS - usar lista plana para evitar erro com listas aninhadas
        x_data = x.to_list(nested=False)

        if len(x_data) == 0:
            return x

        mean_square = sum(val * val for val in x_data) / len(x_data)
        rms = math.sqrt(mean_square + self.eps)

        # Normalizar e aplicar peso - usar lista plana
        weight_data = self.weight.to_list(nested=False)
        result_data = []
        for i, val in enumerate(x_data):
            w = weight_data[i % len(weight_data)]
            result_data.append(val / rms * w)

        result = Tensor(x.shape, device=x.device)
        result.load(result_data)

        return result

    def _rms_norm_cpp(self, x: Tensor) -> Tensor:
        """
        Implementação C++ de RMSNorm.

        Nota: Implementação quando DLL estiver disponível.
        Atualmente fallback para Python.
        """
        return self._rms_norm_python(x)

    def extra_repr(self) -> str:
        """Representação string da camada."""
        return f"dim={self.dim}, eps={self.eps}"
