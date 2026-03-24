"""
Qwen3-VL-2B Sampling Functions

Uses C++ backend (sampling_ops, cpp_tensor_ops) for high performance.
"""

import ctypes
import logging
from typing import Any, List, Union

from inference_pio.models.qwen3_vl_2b.ops import sampling_ops
from inference_pio.plugins.cpu.cpp_tensor_ops_wrapper import cpp_tensor_ops

logger = logging.getLogger(__name__)

ArrayLike = List[float]
TensorLike = Any


def sample_logits(
    logits: Union[TensorLike, ArrayLike],
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.9,
    return_tensor: bool = False,
) -> Union[int, TensorLike]:
    """Unified sampling - auto-detects input type."""
    if hasattr(logits, "to_list") and hasattr(logits, "shape"):
        return sample_logits_tensor(logits, temperature, top_k, top_p, return_tensor)
    else:
        return sample_logits_list(logits, temperature, top_k, top_p)


def sample_logits_tensor(
    logits: TensorLike,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.9,
    return_tensor: bool = False,
) -> Union[int, TensorLike]:
    """Sample from logits Tensor."""
    from inference_pio.core.engine.backend import Tensor

    if len(logits.shape) == 3:
        B, seq_len, V = logits.shape
        logits = logits.slice([0, seq_len - 1, 0], [B, 1, V])
    else:
        B, V = logits.shape[0], logits.shape[1] if len(logits.shape) == 2 else logits.shape[2]

    logits_list = logits.to_list()
    sampled_ids = []

    for b in range(B):
        start_idx = b * V if len(logits.shape) == 2 else b * V
        end_idx = start_idx + V
        batch_logits = logits_list[start_idx:end_idx]
        token_id = sample_logits_list(batch_logits, temperature, top_k, top_p)
        sampled_ids.append(token_id)

    if return_tensor:
        result = Tensor([B, 1])
        result.load([float(x) for x in sampled_ids])
        return result
    else:
        return sampled_ids[0] if B == 1 else sampled_ids


def sample_logits_list(
    logits: ArrayLike, temperature: float = 1.0, top_k: int = 50, top_p: float = 0.9
) -> int:
    """Sample from logits using C++ backend."""
    V = len(logits)

    if V == 0:
        logger.warning("Empty logits, returning 0")
        return 0

    # Apply temperature
    if temperature != 1.0 and temperature > 0:
        scaled_logits = [v / temperature for v in logits]
    elif temperature <= 0:
        logger.warning(f"Invalid temperature {temperature}, using 1.0")
        scaled_logits = logits
        temperature = 1.0
    else:
        scaled_logits = logits

    # Use C++ softmax (numerically stable)
    probs = cpp_tensor_ops.softmax(scaled_logits)

    # Apply Top-K and Top-P filtering
    if top_k > 0 and top_k < V:
        probs = _apply_top_k_mask(probs, top_k)

    if top_p < 1.0 and top_p > 0:
        probs = _apply_top_p_mask(probs, top_p)

    # Sample using C++ backend
    # CORREÇÃO: Converter lista para array ctypes
    FloatArray = ctypes.c_float * len(probs)
    c_probs = FloatArray(*probs)

    # Sample using C++ backend (argtypes já configurado em sampling_ops.py)
    if top_k > 0 and top_p < 1.0:
        token_id = sampling_ops.topk_top_p_sampling(c_probs, V, top_k, ctypes.c_float(top_p))
    elif top_k > 0:
        token_id = sampling_ops.topk_multinomial_sample(c_probs, V, top_k)
    elif top_p < 1.0:
        token_id = sampling_ops.top_p_sampling(c_probs, V, ctypes.c_float(top_p))
    else:
        token_id = sampling_ops.multinomial_sample(c_probs, V)

    return token_id


def _apply_top_k_mask(probs: List[float], k: int) -> List[float]:
    """Apply Top-K mask to probabilities."""
    if k <= 0 or k >= len(probs):
        return probs

    indexed = list(enumerate(probs))
    indexed.sort(key=lambda x: x[1], reverse=True)
    threshold = indexed[k - 1][1] if k <= len(indexed) else 0
    masked = [p if p >= threshold else 0.0 for p in probs]

    total = sum(masked)
    if total > 0:
        masked = [p / total for p in masked]

    return masked


def _apply_top_p_mask(probs: List[float], p: float) -> List[float]:
    """Apply Top-P (nucleus) mask to probabilities."""
    if p >= 1.0 or p <= 0:
        return probs

    indexed = list(enumerate(probs))
    indexed.sort(key=lambda x: x[1], reverse=True)

    cumsum = 0.0
    cutoff = len(probs)
    for i, (_, prob) in enumerate(indexed):
        cumsum += prob
        if cumsum >= p:
            cutoff = i + 1
            break

    nucleus_indices = set(idx for idx, _ in indexed[:cutoff])
    masked = [p if i in nucleus_indices else 0.0 for i, p in enumerate(probs)]

    total = sum(masked)
    if total > 0:
        masked = [p / total for p in masked]

    return masked


def argmax(logits: Union[TensorLike, ArrayLike]) -> int:
    """Argmax using C++ backend."""
    if hasattr(logits, "to_list"):
        logits = logits.to_list()
    return sampling_ops.argmax(logits)


def greedy_decode(logits: Union[TensorLike, ArrayLike]) -> int:
    """Greedy decoding (alias for argmax)."""
    return argmax(logits)


def apply_temperature(logits: ArrayLike, temperature: float) -> ArrayLike:
    """Apply temperature scaling."""
    if temperature <= 0:
        logger.warning(f"Invalid temperature {temperature}, using 1.0")
        temperature = 1.0
    if temperature == 1.0:
        return logits
    return [v / temperature for v in logits]


def apply_repetition_penalty(
    logits: ArrayLike, generated_tokens: List[int], penalty: float = 1.0
) -> ArrayLike:
    """Apply repetition penalty using C++ backend."""
    if penalty == 1.0 or not generated_tokens:
        return logits
    return sampling_ops.apply_repetition_penalty(logits, generated_tokens, penalty)


__all__ = [
    "sample_logits",
    "sample_logits_tensor",
    "sample_logits_list",
    "argmax",
    "greedy_decode",
    "apply_temperature",
    "apply_repetition_penalty",
]
