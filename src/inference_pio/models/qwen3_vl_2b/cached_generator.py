"""
DEPRECATED: This module is deprecated.

Use Qwen3VLGenerator from inference_pio.models.qwen3_vl_2b instead.

Example:
    from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator
    generator = Qwen3VLGenerator(model_path)
    output = generator.generate("prompt")

The token caching functionality is now integrated into Qwen3VLGenerator.
This module will be removed in version 2.0.

Cached Generator for Qwen3-VL-2B

This module provides cached generation capabilities for the Qwen3-VL-2B model.
It re-exports the TokenCache and CachedGenerator classes from token_cache.py.

Usage:
    >>> from inference_pio.models.qwen3_vl_2b.cached_generator import (
    ...     TokenCache, CachedGenerator
    ... )
    >>>
    >>> cached_gen = CachedGenerator(model, cache_size=10000)
    >>> output = cached_gen.generate(input_ids, max_new_tokens=100)
"""

from .token_cache import CachedGenerator, PrefixCache, TokenCache

__all__ = [
    "TokenCache",
    "CachedGenerator",
    "PrefixCache",
]
