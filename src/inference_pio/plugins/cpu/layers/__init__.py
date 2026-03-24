"""
Layers do Plugin CPU

Camadas neurais otimizadas para CPU:
- CPUMlpLayer: Multi-Layer Perceptron
- CPUAttentionLayer: Multi-head self-attention
- CPURMSNorm: RMS Normalization

Autocontido: Zero imports de plugins/common/
"""

from .attention import CPUAttentionLayer
from .mlp import CPUMlpLayer
from .norm import CPURMSNorm

__all__ = ["CPUMlpLayer", "CPUAttentionLayer", "CPURMSNorm"]
