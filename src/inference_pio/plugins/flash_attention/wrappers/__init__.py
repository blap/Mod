"""
Flash Attention Wrappers

Wrappers para diferentes versões do Flash Attention:
- v1_wrapper: Flash Attention V1 (tiled algorithm básico)
- v2_wrapper: Flash Attention V2 (register sharing optimized)
- v3_wrapper: Flash Attention V3 (warp specialization)
"""

from .v1_wrapper import FlashAttentionV1Wrapper
from .v2_wrapper import FlashAttentionV2Wrapper
from .v3_wrapper import FlashAttentionV3Wrapper

__all__ = [
    "FlashAttentionV1Wrapper",
    "FlashAttentionV2Wrapper",
    "FlashAttentionV3Wrapper",
]
