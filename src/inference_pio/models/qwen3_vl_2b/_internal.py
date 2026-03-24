"""
Internal Classes for Qwen3-VL-2B Package

This module contains internal implementation classes used by Qwen3VLInferencePipeline.
These classes are NOT part of the public API and should not be used directly.

Public API:
    from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

Internal Classes (DO NOT USE DIRECTLY):
    - Qwen3VL2BModel - Base model implementation
    - LazyQwen3VL2BModel - Lazy loading model
    - ContinuousBatchGenerator - Batched generation
    - Qwen3VLGenerator - Standalone generator
    - SpeculativeGenerator - Speculative decoding
    - AdvancedSpeculativeGenerator - Advanced speculative decoding
"""

# Import all internal classes
# These are implementation details, not public API

from .advanced_draft_model import (
    AdvancedDraftModel,
    AdvancedSpeculativeGenerator,
    DraftModelConfig,
    SpeculativeDecodingConfig,
)
from .draft_model import (
    DraftAttention,
    DraftDecoderLayer,
    DraftMLP,
    DraftModel,
    SpeculativeGenerator,
)
from .generator import (
    BatchedGenerationRequest,
    ContinuousBatchGenerator,
    GenerationRequest,
    GenerationResult,
    TokenCacheManager,
)
from .model import Qwen3VL2BModel
from .model_lazy import LazyModelLoader, LazyQwen3VL2BModel
from .qwen3vl_generator import GenerationConfig, Qwen3VLGenerator

# Re-export for internal use by inference_pipeline.py
__all__ = [
    # Main model classes
    "Qwen3VL2BModel",
    "LazyQwen3VL2BModel",
    "LazyModelLoader",
    # Generator classes
    "ContinuousBatchGenerator",
    "Qwen3VLGenerator",
    "GenerationRequest",
    "GenerationResult",
    "TokenCacheManager",
    "BatchedGenerationRequest",
    "GenerationConfig",
    # Speculative decoding classes
    "SpeculativeGenerator",
    "AdvancedSpeculativeGenerator",
    "DraftModel",
    "AdvancedDraftModel",
    "DraftAttention",
    "DraftMLP",
    "DraftDecoderLayer",
    "DraftModelConfig",
    "SpeculativeDecodingConfig",
]
