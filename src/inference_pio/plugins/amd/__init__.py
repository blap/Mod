"""
AMD OpenCL Plugin Package

Plugin AMD OpenCL autocontido sem dependências externas.
"""

from .plugin import (
    AMDOpenCLPlugin,
    AMDConfig,
    create_amd_opencl_plugin,
)

from .layers.mlp import AMDMlpLayer
from .layers.attention import AMDAttentionLayer
from .layers.norm import AMDRMSNorm

__all__ = [
    "AMDOpenCLPlugin",
    "AMDConfig",
    "AMDMlpLayer",
    "AMDAttentionLayer",
    "AMDRMSNorm",
    "create_amd_opencl_plugin",
]
