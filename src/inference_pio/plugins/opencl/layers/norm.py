"""
Camada RMSNorm para OpenCL Plugin

Implementa RMS Normalization usando OpenCL.
Não importa nada de common/, plugins/cpu/, plugins/cuda/, ou models/.
"""

from typing import Optional

from inference_pio.core.engine.backend import Module, Tensor


class OpenCLRMSNorm(Module):
    """
    Camada RMS Normalization para OpenCL.

    Implementa:
        RMSNorm(x) = x / sqrt(mean(x^2) + eps) * weight

    RMSNorm normaliza usando a raiz quadrada da média dos quadrados,
    sem subtrair a média (diferente de LayerNorm).
    """

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        device: str = "cpu",
        skip_init: bool = False,
    ):
        """
        Inicializa camada RMSNorm.

        Args:
            dim: Dimensão da entrada
            eps: Epsilon para estabilidade numérica
            device: Dispositivo
            skip_init: Se True, não inicializa pesos
        """
        super().__init__()

        if dim <= 0:
            raise ValueError("dim deve ser > 0")
        if eps < 0:
            raise ValueError("eps deve ser >= 0")

        self.dim = dim
        self.eps = eps
        self.device = device

        # Peso de escala
        self.weight = Tensor([dim], device=device)

        if not skip_init:
            self.weight.fill(1.0)

        self.register_parameter("weight", self.weight)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x: Tensor de entrada

        Returns:
            Tensor normalizado
        """
        return x.rms_norm(self.weight, self.eps)

    def load_weights(self, weight_data):
        """
        Carrega pesos.

        Args:
            weight_data: Dados para o peso
        """
        self.weight.load(weight_data)
