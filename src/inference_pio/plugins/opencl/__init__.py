"""
OpenCL Plugin - Autocontido (Zero Dependencies)

Plugin OpenCL completamente autocontido sem dependências externas.
"""

from .plugin import (
    OpenCLPlugin,
    OpenCLMlpLayer,
    OpenCLAttentionLayer,
    OpenCLRMSNorm,
)

__all__ = [
    "OpenCLPlugin",
    "OpenCLMlpLayer",
    "OpenCLAttentionLayer",
    "OpenCLRMSNorm",
]
