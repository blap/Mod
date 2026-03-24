"""
Flash Attention Module - Inference PIO

Módulo Flash Attention reorganizado com separação clara por versão:
- FA1: Tiled algorithm básico
- FA2: Register sharing, loop fusion  
- FA3: Warp specialization
- FA4: Placeholder (Hopper/Blackwell)

Para mais informações, consulte o README.md neste diretório.
"""

from .flash_attention import (
    init,
    get_version_info,
    flash_attention,
    flash_attention_v1_forward,
    flash_attention_v2_forward,
    flash_attention_v3_forward,
    flash_attention_v3_mqa_forward,
    flash_attention_unified_forward,
)

__version__ = "1.0.0"
__author__ = "Inference PIO Team"

__all__ = [
    "init",
    "get_version_info",
    "flash_attention",
    "flash_attention_v1_forward",
    "flash_attention_v2_forward",
    "flash_attention_v3_forward",
    "flash_attention_v3_mqa_forward",
    "flash_attention_unified_forward",
]
