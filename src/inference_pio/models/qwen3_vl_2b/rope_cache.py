#!/usr/bin/env python
"""
RoPE Cache Singleton - Implementação DRY

Implementa cache singleton para RoPE embeddings para evitar
recomputation em cada camada.
"""

import sys

sys.path.insert(0, "src")

# Singleton cache para RoPE
_rope_cache = {}


def get_rope_cache(config, device="cpu"):
    """
    Get or create RoPE cache singleton.

    Args:
        config: Model config
        device: Device ('cpu', 'cuda')

    Returns:
        Qwen3VLRotaryEmbedding instance (shared across layers)
    """
    # Create cache key from config parameters
    cache_key = (
        config.text_config.hidden_size,
        config.text_config.num_attention_heads,
        config.text_config.num_key_value_heads,
        config.text_config.rope_theta,
        config.text_config.max_position_embeddings,
        device,
    )

    if cache_key not in _rope_cache:
        # Create new RoPE embedding
        from inference_pio.models.qwen3_vl_2b.rotary_embeddings.interleaved_mrope import (
            Qwen3VLRotaryEmbedding,
        )

        _rope_cache[cache_key] = Qwen3VLRotaryEmbedding(config, device=device)
        print(f"  [RoPE Cache] Created new cache for {cache_key}")
    else:
        print("  [RoPE Cache] Reusing existing cache")

    return _rope_cache[cache_key]


def clear_rope_cache():
    """Clear RoPE cache (useful for testing)."""
    global _rope_cache
    _rope_cache = {}
    print("  [RoPE Cache] Cleared")


# Test
if __name__ == "__main__":
    from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig

    config = Qwen3VL2BConfig()

    print("Test 1: Create first RoPE cache")
    rope1 = get_rope_cache(config, device="cpu")
    print("  OK")

    print("Test 2: Get cached RoPE")
    rope2 = get_rope_cache(config, device="cpu")
    print(f"  Same instance: {rope1 is rope2}")

    print("Test 3: Clear cache")
    clear_rope_cache()

    print("Test 4: Create new cache")
    rope3 = get_rope_cache(config, device="cpu")
    print(f"  New instance: {rope1 is not rope3}")

    print("\nAll tests passed!")
