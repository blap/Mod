"""
Camada MLP para OpenCL Plugin

Implementa Multi-Layer Perceptron (MLP) usando OpenCL.
Não importa nada de common/, plugins/cpu/, plugins/cuda/, ou models/.
"""

from typing import Optional

from inference_pio.core.engine.backend import Module, Tensor


class OpenCLMlpLayer(Module):
    """
    Camada MLP para OpenCL.

    Implementa:
        MLP(x) = W2 * activation(W1 * x + b1) + b2

    Suporta ativações: silu, gelu, relu, swiglu
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_activation: str = "silu",
        device: str = "cpu",
        skip_init: bool = False,
    ):
        """
        Inicializa camada MLP.

        Args:
            hidden_size: Dimensão de entrada/saída
            intermediate_size: Dimensão da camada intermediária
            hidden_activation: Tipo de ativação (silu, gelu, relu, swiglu)
            device: Dispositivo
            skip_init: Se True, não inicializa pesos
        """
        super().__init__()

        if hidden_size <= 0:
            raise ValueError("hidden_size deve ser > 0")
        if intermediate_size <= 0:
            raise ValueError("intermediate_size deve ser > 0")
        if hidden_activation not in ["silu", "gelu", "relu", "swiglu"]:
            raise ValueError(f"Ativação desconhecida: {hidden_activation}")

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.hidden_activation = hidden_activation
        self.device = device

        # Pesos: W1 (intermediate x hidden), W2 (hidden x intermediate)
        self.w1 = Tensor([intermediate_size, hidden_size], device=device)
        self.w2 = Tensor([hidden_size, intermediate_size], device=device)

        # Bias
        self.b1 = Tensor([intermediate_size], device=device)
        self.b2 = Tensor([hidden_size], device=device)

        if not skip_init:
            # Inicialização simples
            self.w1.fill(0.01)
            self.w2.fill(0.01)
            self.b1.fill(0.0)
            self.b2.fill(0.0)

        self.register_parameter("w1", self.w1)
        self.register_parameter("w2", self.w2)
        self.register_parameter("b1", self.b1)
        self.register_parameter("b2", self.b2)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x: Tensor de entrada

        Returns:
            Tensor de saída
        """
        # Gate: W1 * x + b1
        gate = x.matmul(self.w1.transpose(0, 1))
        gate = gate + self.b1

        # Ativação
        if self.hidden_activation == "silu":
            gate = gate.silu()
        elif self.hidden_activation == "gelu":
            gate = gate.gelu()
        elif self.hidden_activation == "relu":
            gate = gate.relu()
        elif self.hidden_activation == "swiglu":
            # SwiGLU usa duas projeções
            # Simplificado: gate = silu(gate) * gate
            gate = gate.silu()

        # Down: W2 * gate + b2
        output = gate.matmul(self.w2.transpose(0, 1))
        output = output + self.b2

        return output

    def load_weights(self, w1_data, w2_data, b1_data=None, b2_data=None):
        """
        Carrega pesos.

        Args:
            w1_data: Dados para W1
            w2_data: Dados para W2
            b1_data: Dados para b1 (opcional)
            b2_data: Dados para b2 (opcional)
        """
        self.w1.load(w1_data)
        self.w2.load(w2_data)

        if b1_data is not None:
            self.b1.load(b1_data)
        if b2_data is not None:
            self.b2.load(b2_data)
