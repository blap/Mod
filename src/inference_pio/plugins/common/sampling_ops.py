"""
Sampling Operations - Python Wrapper

Provides efficient sampling operations for token generation:
- Argmax: Greedy decoding (select highest probability token)
- Multinomial: Sample from probability distribution
- Top-K: Sample from top-k most probable tokens
- Top-P (Nucleus): Sample from smallest set with cumulative prob > p
- Repetition Penalty: Penalize repeated tokens

Usage:
    from inference_pio.plugins.common import sampling_ops

    # Greedy decoding
    token_id = sampling_ops.argmax(probs, vocab_size)

    # Multinomial sampling
    token_id = sampling_ops.multinomial_sample(probs, vocab_size)

    # Top-K sampling
    token_id = sampling_ops.topk_multinomial_sample(probs, vocab_size, k=50)

    # Top-P (nucleus) sampling
    token_id = sampling_ops.top_p_sampling(probs, vocab_size, p=0.9)

    # Combined Top-K + Top-P
    token_id = sampling_ops.topk_top_p_sampling(probs, vocab_size, k=50, p=0.9)

    # Apply repetition penalty
    sampling_ops.apply_repetition_penalty(logits, vocab_size, generated_tokens, penalty=1.1)
"""

import ctypes
from pathlib import Path
from typing import List, Optional

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    """Load the C++ sampling_ops library."""
    global _lib
    if _lib is not None:
        return _lib

    possible_names = [
        "libsampling_ops.dll",
        "libsampling_ops.so",
        "sampling_ops.dll",
        "sampling_ops.so",
    ]
    search_paths = [Path(__file__).parent]

    for base_path in search_paths:
        for name in possible_names:
            lib_path = base_path / name
            if lib_path.exists():
                try:
                    _lib = ctypes.CDLL(str(lib_path))
                    _setup_function_signatures(_lib)
                    return _lib
                except OSError:
                    pass
    return None


def _get_library() -> Optional[ctypes.CDLL]:
    return _load_library()


def _setup_function_signatures(lib: ctypes.CDLL) -> None:
    """Setup C++ function signatures for ctypes."""
    # argmax
    lib.argmax.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]
    lib.argmax.restype = ctypes.c_int

    # argmax_batched
    lib.argmax_batched.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.argmax_batched.restype = None

    # multinomial_sample
    lib.multinomial_sample.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]
    lib.multinomial_sample.restype = ctypes.c_int

    # multinomial_sample_seed
    lib.multinomial_sample_seed.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_uint,
    ]
    lib.multinomial_sample_seed.restype = ctypes.c_int

    # topk_multinomial_sample
    lib.topk_multinomial_sample.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.topk_multinomial_sample.restype = ctypes.c_int

    # top_p_sampling
    lib.top_p_sampling.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_float]
    lib.top_p_sampling.restype = ctypes.c_int

    # topk_top_p_sampling
    lib.topk_top_p_sampling.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
    ]
    lib.topk_top_p_sampling.restype = ctypes.c_int

    # apply_repetition_penalty
    lib.apply_repetition_penalty.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_float,
    ]
    lib.apply_repetition_penalty.restype = None

    # apply_repetition_penalty_unique
    lib.apply_repetition_penalty_unique.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_float,
    ]
    lib.apply_repetition_penalty_unique.restype = None

    # apply_repetition_penalty_batched
    lib.apply_repetition_penalty_batched.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_float,
    ]
    lib.apply_repetition_penalty_batched.restype = None

    # Version
    lib.get_sampling_ops_version.argtypes = []
    lib.get_sampling_ops_version.restype = ctypes.c_char_p

    # Utility functions
    lib.get_parallel_threshold.argtypes = []
    lib.get_parallel_threshold.restype = ctypes.c_int

    lib.get_max_top_k.argtypes = []
    lib.get_max_top_k.restype = ctypes.c_int

    lib.get_min_top_p.argtypes = []
    lib.get_min_top_p.restype = ctypes.c_float

    lib.get_max_top_p.argtypes = []
    lib.get_max_top_p.restype = ctypes.c_float

    lib.get_min_penalty.argtypes = []
    lib.get_min_penalty.restype = ctypes.c_float

    lib.get_max_penalty.argtypes = []
    lib.get_max_penalty.restype = ctypes.c_float


# ============================================================================
# Argmax Sampling
# ============================================================================


def argmax(logits: List[float]) -> int:
    """
    Argmax: Find index of maximum value (greedy decoding).

    Args:
        logits: Input logits/probabilities array

    Returns:
        Index of maximum value
    """
    lib = _get_library()
    size = len(logits)

    if lib is not None:
        logits_array = (ctypes.c_float * size)(*logits)
        return lib.argmax(logits_array, size)
    else:
        return _argmax_python(logits)


def argmax_batched(logits: List[float], batch: int, size_per_batch: int) -> List[int]:
    """
    Argmax with batch processing.

    Args:
        logits: Input array [batch, size_per_batch]
        batch: Number of batches
        size_per_batch: Size of each batch

    Returns:
        List of argmax indices [batch]
    """
    lib = _get_library()
    total_size = batch * size_per_batch

    if lib is not None:
        logits_array = (ctypes.c_float * total_size)(*logits)
        output_array = (ctypes.c_int * batch)()
        lib.argmax_batched(logits_array, batch, size_per_batch, output_array)
        return list(output_array)
    else:
        return _argmax_batched_python(logits, batch, size_per_batch)


# ============================================================================
# Multinomial Sampling
# ============================================================================


def multinomial_sample(probs: List[float], seed: Optional[int] = None) -> int:
    """
    Multinomial sampling from probabilities.

    Samples a token index according to the probability distribution.

    Args:
        probs: Probability array (should sum to 1.0)
        seed: Optional random seed for reproducibility

    Returns:
        Sampled token index
    """
    lib = _get_library()
    size = len(probs)

    if lib is not None:
        probs_array = (ctypes.c_float * size)(*probs)
        if seed is not None:
            return lib.multinomial_sample_seed(probs_array, size, seed)
        else:
            return lib.multinomial_sample(probs_array, size)
    else:
        return _multinomial_sample_python(probs)


# ============================================================================
# Top-K Sampling
# ============================================================================


def topk_multinomial_sample(probs: List[float], k: int) -> int:
    """
    Top-K multinomial sampling.

    Samples from the k most probable tokens.

    Args:
        probs: Probability array
        k: Number of top tokens to consider

    Returns:
        Sampled token index
    """
    lib = _get_library()
    size = len(probs)

    if lib is not None:
        probs_array = (ctypes.c_float * size)(*probs)
        return lib.topk_multinomial_sample(probs_array, size, k)
    else:
        return _topk_multinomial_sample_python(probs, k)


# ============================================================================
# Top-P (Nucleus) Sampling
# ============================================================================


def top_p_sampling(probs: List[float], p: float) -> int:
    """
    Top-P (Nucleus) sampling.

    Samples from the smallest set of tokens whose cumulative
    probability exceeds p.

    Args:
        probs: Probability array
        p: Cumulative probability threshold (0.0 to 1.0)

    Returns:
        Sampled token index
    """
    lib = _get_library()
    size = len(probs)

    if lib is not None:
        probs_array = (ctypes.c_float * size)(*probs)
        return lib.top_p_sampling(probs_array, size, p)
    else:
        return _top_p_sampling_python(probs, p)


def topk_top_p_sampling(probs: List[float], k: int, p: float) -> int:
    """
    Combined Top-K and Top-P sampling.

    Args:
        probs: Probability array
        k: Top-k value
        p: Top-p value

    Returns:
        Sampled token index
    """
    lib = _get_library()
    size = len(probs)

    if lib is not None:
        probs_array = (ctypes.c_float * size)(*probs)
        return lib.topk_top_p_sampling(probs_array, size, k, p)
    else:
        return _topk_top_p_sampling_python(probs, k, p)


# ============================================================================
# Repetition Penalty
# ============================================================================


def apply_repetition_penalty(
    logits: List[float], generated_tokens: List[int], penalty: float = 1.0
) -> List[float]:
    """
    Apply repetition penalty to logits.

    Penalizes tokens that have been generated before.

    Args:
        logits: Input/output logits array
        generated_tokens: Array of previously generated token IDs
        penalty: Penalty value (1.0 = no penalty, > 1.0 discourages repetition)

    Returns:
        Modified logits
    """
    lib = _get_library()
    size = len(logits)
    num_generated = len(generated_tokens)

    if lib is not None:
        logits_array = (ctypes.c_float * size)(*logits)
        tokens_array = (ctypes.c_int * num_generated)(*generated_tokens)
        lib.apply_repetition_penalty_unique(
            logits_array, size, tokens_array, num_generated, penalty
        )
        return list(logits_array)
    else:
        return _apply_repetition_penalty_python(logits, generated_tokens, penalty)


def apply_repetition_penalty_batched(
    logits: List[float],
    batch: int,
    vocab_size: int,
    generated_tokens: List[List[int]],
    penalty: float = 1.0,
) -> List[float]:
    """
    Apply repetition penalty to batched logits.

    Args:
        logits: Input/output array [batch, vocab_size]
        batch: Number of sequences
        vocab_size: Vocabulary size
        generated_tokens: Generated tokens for each sequence
        penalty: Penalty value

    Returns:
        Modified logits
    """
    lib = _get_library()

    if lib is not None:
        # Flatten generated tokens
        max_generated = max(len(tokens) for tokens in generated_tokens) if generated_tokens else 0
        flat_tokens = []
        num_generated = []
        for tokens in generated_tokens:
            flat_tokens.extend(tokens + [0] * (max_generated - len(tokens)))
            num_generated.append(len(tokens))

        logits_array = (ctypes.c_float * len(logits))(*logits)
        tokens_array = (ctypes.c_int * len(flat_tokens))(*flat_tokens)
        num_array = (ctypes.c_int * batch)(*num_generated)

        lib.apply_repetition_penalty_batched(
            logits_array, batch, vocab_size, tokens_array, num_array, max_generated, penalty
        )
        return list(logits_array)
    else:
        # Python fallback
        result = list(logits)
        for b in range(batch):
            start = b * vocab_size
            end = start + vocab_size
            result[start:end] = _apply_repetition_penalty_python(
                result[start:end], generated_tokens[b] if b < len(generated_tokens) else [], penalty
            )
        return result


# ============================================================================
# Python Fallback Implementations
# ============================================================================


def _argmax_python(logits: List[float]) -> int:
    """Pure Python argmax."""
    if not logits:
        return 0
    max_idx = 0
    max_val = logits[0]
    for i, val in enumerate(logits):
        if val > max_val:
            max_val = val
            max_idx = i
    return max_idx


def _argmax_batched_python(logits: List[float], batch: int, size_per_batch: int) -> List[int]:
    """Pure Python batched argmax."""
    results = []
    for b in range(batch):
        start = b * size_per_batch
        end = start + size_per_batch
        results.append(_argmax_python(logits[start:end]))
    return results


def _multinomial_sample_python(probs: List[float]) -> int:
    """Pure Python multinomial sampling."""
    import random

    r = random.random()
    cumsum = 0.0
    for i, p in enumerate(probs):
        cumsum += p
        if r <= cumsum:
            return i
    return len(probs) - 1


def _topk_multinomial_sample_python(probs: List[float], k: int) -> int:
    """Pure Python top-k sampling."""
    import random

    if k <= 0:
        return _multinomial_sample_python(probs)

    # Get top-k indices
    indexed = list(enumerate(probs))
    indexed.sort(key=lambda x: x[1], reverse=True)
    topk = indexed[:k]

    # Renormalize
    topk_sum = sum(p for _, p in topk)
    if topk_sum <= 0:
        return topk[0][0]

    r = random.random() * topk_sum
    cumsum = 0.0
    for idx, p in topk:
        cumsum += p
        if r <= cumsum:
            return idx

    return topk[-1][0]


def _top_p_sampling_python(probs: List[float], p: float) -> int:
    """Pure Python top-p sampling."""
    import random

    # Clamp p
    if p < 0.01:
        p = 0.01
    elif p > 1.0:
        p = 1.0

    # Sort by probability descending
    indexed = list(enumerate(probs))
    indexed.sort(key=lambda x: x[1], reverse=True)

    # Find nucleus
    cumsum = 0.0
    cutoff = len(indexed)
    for i, (_, prob) in enumerate(indexed):
        cumsum += prob
        if cumsum >= p:
            cutoff = i + 1
            break

    if cutoff < 1:
        cutoff = 1

    # Renormalize nucleus
    nucleus = indexed[:cutoff]
    nucleus_sum = sum(prob for _, prob in nucleus)
    if nucleus_sum <= 0:
        return nucleus[0][0]

    r = random.random() * nucleus_sum
    cumsum = 0.0
    for idx, prob in nucleus:
        cumsum += prob
        if r <= cumsum:
            return idx

    return nucleus[-1][0]


def _topk_top_p_sampling_python(probs: List[float], k: int, p: float) -> int:
    """Pure Python combined top-k + top-p sampling."""
    import random

    # Clamp values
    if k <= 0:
        k = len(probs)
    if k > len(probs):
        k = len(probs)
    if p < 0.01:
        p = 0.01
    elif p > 1.0:
        p = 1.0

    # Get top-k
    indexed = list(enumerate(probs))
    indexed.sort(key=lambda x: x[1], reverse=True)
    topk = indexed[:k]

    # Find nucleus within top-k
    cumsum = 0.0
    cutoff = k
    for i, (_, prob) in enumerate(topk):
        cumsum += prob
        if cumsum >= p:
            cutoff = i + 1
            break

    if cutoff < 1:
        cutoff = 1

    nucleus = topk[:cutoff]
    nucleus_sum = sum(prob for _, prob in nucleus)
    if nucleus_sum <= 0:
        return nucleus[0][0]

    r = random.random() * nucleus_sum
    cumsum = 0.0
    for idx, prob in nucleus:
        cumsum += prob
        if r <= cumsum:
            return idx

    return nucleus[-1][0]


def _apply_repetition_penalty_python(
    logits: List[float], generated_tokens: List[int], penalty: float
) -> List[float]:
    """Pure Python repetition penalty."""
    if penalty == 1.0 or not generated_tokens:
        return list(logits)

    # Clamp penalty
    if penalty < 0.1:
        penalty = 0.1
    elif penalty > 10.0:
        penalty = 10.0

    result = list(logits)
    inv_penalty = 1.0 / penalty

    for token_id in set(generated_tokens):  # Use set for unique tokens
        if 0 <= token_id < len(result):
            if result[token_id] > 0:
                result[token_id] *= inv_penalty
            else:
                result[token_id] *= penalty

    return result


# ============================================================================
# Utility Functions
# ============================================================================


def get_version() -> str:
    """Get sampling_ops library version."""
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallback)"
    version = lib.get_sampling_ops_version()
    return version.decode("utf-8") if version else "Unknown"


def get_parallel_threshold() -> int:
    """Get parallel threshold."""
    lib = _get_library()
    if lib is not None:
        return lib.get_parallel_threshold()
    return 4096


def get_max_top_k() -> int:
    """Get maximum top-k value."""
    lib = _get_library()
    if lib is not None:
        return lib.get_max_top_k()
    return 10000


def get_min_top_p() -> float:
    """Get minimum top-p value."""
    lib = _get_library()
    if lib is not None:
        return lib.get_min_top_p()
    return 0.01


def get_max_top_p() -> float:
    """Get maximum top-p value."""
    lib = _get_library()
    if lib is not None:
        return lib.get_max_top_p()
    return 1.0


def get_min_penalty() -> float:
    """Get minimum penalty value."""
    lib = _get_library()
    if lib is not None:
        return lib.get_min_penalty()
    return 0.1


def get_max_penalty() -> float:
    """Get maximum penalty value."""
    lib = _get_library()
    if lib is not None:
        return lib.get_max_penalty()
    return 10.0


__all__ = [
    "argmax",
    "argmax_batched",
    "multinomial_sample",
    "topk_multinomial_sample",
    "top_p_sampling",
    "topk_top_p_sampling",
    "apply_repetition_penalty",
    "apply_repetition_penalty_batched",
    "get_version",
    "get_parallel_threshold",
    "get_max_top_k",
    "get_min_top_p",
    "get_max_top_p",
    "get_min_penalty",
    "get_max_penalty",
]
