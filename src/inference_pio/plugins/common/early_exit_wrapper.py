"""
Early Exit - Python Wrapper

Confidence-based early exiting with C++ backend.

Usage:
    from inference_pio.plugins.common import early_exit

    # Compute confidence
    confidence = early_exit.compute_confidence(logits, vocab_size)

    # Compute entropy
    entropy = early_exit.compute_entropy_from_logits(logits, vocab_size)

    # Decide early exit
    should_exit = early_exit.should_exit_early(logits, vocab_size, threshold=0.9)

    # Decide exit layer
    exit_layer = early_exit.decide_exit_layer(layer_confidences, num_layers, threshold=0.9)
"""

import ctypes
import os
from pathlib import Path
from typing import List, Optional

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    """Load the C++ early_exit library."""
    global _lib
    if _lib is not None:
        return _lib

    lib_name = "libearly_exit.dll" if os.name == "nt" else "libearly_exit.so"
    lib_path = Path(__file__).parent / lib_name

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

    # compute_confidence
    lib.compute_confidence.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # logits
        ctypes.c_int,  # vocab_size
    ]
    lib.compute_confidence.restype = ctypes.c_float

    # batch_compute_confidence
    lib.batch_compute_confidence.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # logits
        ctypes.c_int,  # batch
        ctypes.c_int,  # vocab_size
        ctypes.POINTER(ctypes.c_float),  # confidences
    ]
    lib.batch_compute_confidence.restype = None

    # compute_entropy
    lib.compute_entropy.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # probs
        ctypes.c_int,  # size
    ]
    lib.compute_entropy.restype = ctypes.c_float

    # compute_entropy_from_logits
    lib.compute_entropy_from_logits.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # logits
        ctypes.c_int,  # size
    ]
    lib.compute_entropy_from_logits.restype = ctypes.c_float

    # should_exit_early
    lib.should_exit_early.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # logits
        ctypes.c_int,  # vocab_size
        ctypes.c_float,  # confidence_threshold
    ]
    lib.should_exit_early.restype = ctypes.c_int

    # should_exit_early_entropy
    lib.should_exit_early_entropy.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # logits
        ctypes.c_int,  # vocab_size
        ctypes.c_float,  # entropy_threshold
    ]
    lib.should_exit_early_entropy.restype = ctypes.c_int

    # should_exit_early_combined
    lib.should_exit_early_combined.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # logits
        ctypes.c_int,  # vocab_size
        ctypes.c_float,  # confidence_threshold
        ctypes.c_float,  # entropy_threshold
        ctypes.c_int,  # use_confidence
        ctypes.c_int,  # use_entropy
    ]
    lib.should_exit_early_combined.restype = ctypes.c_int

    # decide_exit_layer
    lib.decide_exit_layer.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # layer_confidences
        ctypes.c_int,  # num_layers
        ctypes.c_float,  # confidence_threshold
    ]
    lib.decide_exit_layer.restype = ctypes.c_int

    # average_confidence
    lib.average_confidence.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # layer_confidences
        ctypes.c_int,  # num_layers
    ]
    lib.average_confidence.restype = ctypes.c_float

    # get_early_exit_version
    lib.get_early_exit_version.argtypes = []
    lib.get_early_exit_version.restype = ctypes.c_char_p


def compute_confidence(logits: List[float], vocab_size: int) -> float:
    """
    Compute confidence score from logits.

    Args:
        logits: Input logits [vocab_size]
        vocab_size: Vocabulary size

    Returns:
        Confidence score (0.0 to 1.0)
    """
    lib = _get_library()

    if lib is not None:
        logits_array = (ctypes.c_float * len(logits))(*logits)
        return lib.compute_confidence(logits_array, vocab_size)
    else:
        # Python fallback
        return _compute_confidence_python(logits, vocab_size)


def _compute_confidence_python(logits: List[float], vocab_size: int) -> float:
    """Python fallback for confidence computation."""
    import math

    max_logit = max(logits)
    exp_logits = [math.exp(line - max_logit) for line in logits]
    total = sum(exp_logits)
    probs = [e / total for e in exp_logits]

    return max(probs)


def compute_entropy_from_logits(logits: List[float], vocab_size: int) -> float:
    """
    Compute entropy directly from logits.

    Args:
        logits: Input logits
        vocab_size: Vocabulary size

    Returns:
        Entropy value
    """
    lib = _get_library()

    if lib is not None:
        logits_array = (ctypes.c_float * len(logits))(*logits)
        return lib.compute_entropy_from_logits(logits_array, vocab_size)
    else:
        # Python fallback
        return _compute_entropy_from_logits_python(logits, vocab_size)


def _compute_entropy_from_logits_python(logits: List[float], vocab_size: int) -> float:
    """Python fallback for entropy computation."""
    import math

    max_logit = max(logits)
    exp_logits = [math.exp(line - max_logit) for line in logits]
    total = sum(exp_logits)
    probs = [e / total for e in exp_logits]

    entropy = 0.0
    for p in probs:
        if p > 1e-10:
            entropy -= p * math.log(p)

    return entropy


def should_exit_early(
    logits: List[float], vocab_size: int, confidence_threshold: float = 0.9
) -> bool:
    """
    Decide whether to exit early based on confidence threshold.

    Args:
        logits: Input logits
        vocab_size: Vocabulary size
        confidence_threshold: Confidence threshold for early exit

    Returns:
        True if should exit early
    """
    lib = _get_library()

    if lib is not None:
        logits_array = (ctypes.c_float * len(logits))(*logits)
        return lib.should_exit_early(logits_array, vocab_size, confidence_threshold) != 0
    else:
        confidence = compute_confidence(logits, vocab_size)
        return confidence >= confidence_threshold


def should_exit_early_entropy(
    logits: List[float], vocab_size: int, entropy_threshold: float = 1.0
) -> bool:
    """
    Decide whether to exit early based on entropy threshold.

    Args:
        logits: Input logits
        vocab_size: Vocabulary size
        entropy_threshold: Entropy threshold for early exit

    Returns:
        True if should exit early
    """
    lib = _get_library()

    if lib is not None:
        logits_array = (ctypes.c_float * len(logits))(*logits)
        return lib.should_exit_early_entropy(logits_array, vocab_size, entropy_threshold) != 0
    else:
        entropy = compute_entropy_from_logits(logits, vocab_size)
        return entropy <= entropy_threshold


def decide_exit_layer(
    layer_confidences: List[float], num_layers: int, confidence_threshold: float = 0.9
) -> int:
    """
    Decide exit layer based on confidence across layers.

    Args:
        layer_confidences: Confidence scores for each layer
        num_layers: Number of layers
        confidence_threshold: Confidence threshold

    Returns:
        Index of exit layer, num_layers-1 if no early exit
    """
    lib = _get_library()

    if lib is not None:
        conf_array = (ctypes.c_float * len(layer_confidences))(*layer_confidences)
        return lib.decide_exit_layer(conf_array, num_layers, confidence_threshold)
    else:
        # Python fallback
        for i, conf in enumerate(layer_confidences):
            if conf >= confidence_threshold:
                return i
        return num_layers - 1


def get_version() -> str:
    """Get early exit library version."""
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallbacks)"
    version = lib.get_early_exit_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = [
    "compute_confidence",
    "compute_entropy_from_logits",
    "should_exit_early",
    "should_exit_early_entropy",
    "decide_exit_layer",
    "get_version",
]
