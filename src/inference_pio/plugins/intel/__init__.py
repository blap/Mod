"""
Intel OpenCL Plugin Package

Plugin Intel OpenCL autocontido sem dependências externas.
"""

from .plugin import (
    IntelOpenCLPlugin,
    IntelConfig,
    create_intel_opencl_plugin,
)

from .layers.mlp import IntelMlpLayer
from .layers.attention import IntelAttentionLayer
from .layers.norm import IntelRMSNorm

__all__ = [
    "IntelOpenCLPlugin",
    "IntelConfig",
    "IntelMlpLayer",
    "IntelAttentionLayer",
    "IntelRMSNorm",
    "create_intel_opencl_plugin",
]
