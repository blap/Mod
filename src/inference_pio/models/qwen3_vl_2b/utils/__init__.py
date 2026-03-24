"""
Qwen3-VL-2B Utils Package

Utilitários para o modelo Qwen3-VL-2B:
- Sampling (Top-K, Top-P, Temperature)
- Speculative Decoding
"""

from inference_pio.models.qwen3_vl_2b.sampling import (
    apply_repetition_penalty,
    apply_temperature,
    argmax,
    greedy_decode,
    sample_logits,
    sample_logits_list,
    sample_logits_tensor,
)

from .speculative_decode import (
    estimate_speedup,
    generate_draft_tokens,
    generate_draft_tokens_sampled,
    get_version,
    verify_draft_tokens,
)

__all__ = [
    # Sampling
    "sample_logits",
    "sample_logits_tensor",
    "sample_logits_list",
    "argmax",
    "greedy_decode",
    "apply_temperature",
    "apply_repetition_penalty",
    # Speculative Decoding
    "generate_draft_tokens",
    "generate_draft_tokens_sampled",
    "verify_draft_tokens",
    "estimate_speedup",
    "get_version",
]
