"""
CUDA Plugin Layers

Camadas neurais implementadas com CUDA kernels:
- CUDAMlpLayer: Multi-Layer Perceptron
- CUDAAttentionLayer: Attention com flash attention opcional
- CUDARMSNorm: RMS Normalization
"""

from .mlp import CUDAMlpLayer
from .attention import CUDAAttentionLayer
from .norm import CUDARMSNorm

__all__ = ["CUDAMlpLayer", "CUDAAttentionLayer", "CUDARMSNorm"]
