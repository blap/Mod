"""
Qwen3-VL-2B Vision Package

Componentes de visão para o modelo Qwen3-VL-2B:
- Vision Encoder (SigLIP2)
- Patch Merge (2x2 pooling)
"""

from inference_pio.models.qwen3_vl_2b.vision_encoder import (
    SigLIP2VisionEncoder,
    create_siglip2_vision_encoder,
)

from .patch_merge import (
    get_merged_patch_count,
    merge_patches_2x2,
    merge_patches_max,
    merge_patches_weighted,
    version,
)

__all__ = [
    # Vision Encoder
    "SigLIP2VisionEncoder",
    "create_siglip2_vision_encoder",
    # Patch Merge
    "merge_patches_2x2",
    "merge_patches_weighted",
    "merge_patches_max",
    "get_merged_patch_count",
    "version",
]
