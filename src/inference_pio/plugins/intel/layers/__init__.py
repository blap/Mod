"""
Intel Layers Package

Layer implementations for Intel OpenCL plugin.
"""

from .mlp import IntelMlpLayer
from .attention import IntelAttentionLayer
from .norm import IntelRMSNorm

__all__ = [
    "IntelMlpLayer",
    "IntelAttentionLayer",
    "IntelRMSNorm",
]
