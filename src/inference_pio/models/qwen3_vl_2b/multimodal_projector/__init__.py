"""
Multimodal Projector for Qwen3-VL-2B

Implements the Vision-Language Merger with DeepStack support
for multi-level feature injection from vision encoder to LLM decoder.
"""

from .merger import (
    DeepStackManager,
    DeepStackMerger,
    MultiLevelVisionFeatureExtractor,
    Qwen3VLMultimodalProjector,
    VisionLanguageMerger,
    create_deepstack_manager,
    create_multimodal_projector,
    create_vision_language_merger,
)

__all__ = [
    "VisionLanguageMerger",
    "DeepStackMerger",
    "DeepStackManager",
    "MultiLevelVisionFeatureExtractor",
    "Qwen3VLMultimodalProjector",
    "create_vision_language_merger",
    "create_deepstack_manager",
    "create_multimodal_projector",
]
