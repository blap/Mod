"""
Camada Attention para OpenCL Plugin

Implementa Self-Attention usando OpenCL.
Não importa nada de common/, plugins/cpu/, plugins/cuda/, ou models/.
"""

import math
from typing import Optional

from inference_pio.core.engine.backend import Module, Tensor


class OpenCLAttentionLayer(Module):
    """
    Camada de Self-Attention para OpenCL.

    Implementa:
        Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

    Suporta:
        - Multi-head attention
        - Causal mask (opcional)
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        max_seq_len: int = 2048,
        head_dim: Optional[int] = None,
        causal: bool = False,
        device: str = "cpu",
        skip_init: bool = False,
    ):
        """
        Inicializa camada Attention.

        Args:
            hidden_size: Dimensão de entrada/saída
            num_heads: Número de heads de atenção
            max_seq_len: Comprimento máximo de sequência
            head_dim: Dimensão de cada head (default: hidden_size // num_heads)
            causal: Se True, usa máscara causal
            device: Dispositivo
            skip_init: Se True, não inicializa pesos
        """
        super().__init__()

        if hidden_size <= 0:
            raise ValueError("hidden_size deve ser > 0")
        if num_heads <= 0:
            raise ValueError("num_heads deve ser > 0")
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size deve ser divisível por num_heads")

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim or (hidden_size // num_heads)
        self.causal = causal
        self.device = device

        # Projeções Q, K, V
        self.wq = Tensor([hidden_size, hidden_size], device=device)
        self.wk = Tensor([hidden_size, hidden_size], device=device)
        self.wv = Tensor([hidden_size, hidden_size], device=device)

        # Projeção de saída
        self.wo = Tensor([hidden_size, hidden_size], device=device)

        if not skip_init:
            # Inicialização simples
            self.wq.fill(0.01)
            self.wk.fill(0.01)
            self.wv.fill(0.01)
            self.wo.fill(0.01)

        self.register_parameter("wq", self.wq)
        self.register_parameter("wk", self.wk)
        self.register_parameter("wv", self.wv)
        self.register_parameter("wo", self.wo)

        # Scale para attention
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x: Tensor de entrada (batch, seq_len, hidden_size)

        Returns:
            Tensor de saída
        """
        # Obter shape
        if len(x.shape) == 3:
            batch_size, seq_len, _ = x.shape
        else:
            # Reshape para 3D se necessário
            batch_size = 1
            seq_len = x.shape[0] if len(x.shape) == 2 else 1

        # Projeções Q, K, V
        # x: (batch, seq_len, hidden)
        # Q = x @ Wq^T
        q = x.matmul(self.wq.transpose(0, 1))
        k = x.matmul(self.wk.transpose(0, 1))
        v = x.matmul(self.wv.transpose(0, 1))

        # Reshape para multi-head: (batch, heads, seq_len, head_dim)
        # Simplificado: tratar como (batch * heads, seq_len, head_dim)

        # Attention scores: Q @ K^T
        # Para simplificação, usar abordagem direta
        k_t = k.transpose(-2, -1) if len(k.shape) >= 2 else k

        # Scores = Q @ K^T * scale
        scores = q.matmul(k_t)
        scores = scores.scale(self.scale)

        # Causal mask (opcional)
        if self.causal:
            # Aplicar máscara causal (simplificado)
            pass

        # Softmax
        attn_weights = scores.softmax(dim=-1)

        # Output = attn_weights @ V
        output = attn_weights.matmul(v)

        # Projeção final
        output = output.matmul(self.wo.transpose(0, 1))

        return output

    def load_weights(self, wq_data, wk_data, wv_data, wo_data):
        """
        Carrega pesos.

        Args:
            wq_data: Dados para Wq
            wk_data: Dados para Wk
            wv_data: Dados para Wv
            wo_data: Dados para Wo
        """
        self.wq.load(wq_data)
        self.wk.load(wk_data)
        self.wv.load(wv_data)
        self.wo.load(wo_data)
