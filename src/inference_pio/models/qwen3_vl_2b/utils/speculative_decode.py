"""
Speculative Decoding - Python Wrapper for Qwen3-VL-2B

SEM FALLBACK - DLL e OBRIGATORIA.

Draft-verify decoding with C++ backend for accelerated inference.

Usage:
    from inference_pio.models.qwen3_vl_2b.utils.speculative_decode import (
        generate_draft_tokens,
        verify_draft_tokens,
        estimate_speedup
    )

    # Generate draft tokens
    draft_tokens = generate_draft_tokens(
        draft_logits, num_draft, vocab_size
    )

    # Verify draft tokens
    accepted_count, accepted_tokens = verify_draft_tokens(
        target_probs, draft_probs, draft_tokens, vocab_size
    )

    # Estimate speedup
    speedup = estimate_speedup(accepted_counts, draft_cost)
"""

import ctypes
import os
from pathlib import Path
from typing import List, Optional, Tuple

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> ctypes.CDLL:
    """
    Load the C++ speculative_decode library - SEM FALLBACK.

    Returns:
        ctypes.CDLL: Loaded library instance

    Raises:
        RuntimeError: Se DLL nao estiver disponivel
    """
    global _lib
    if _lib is not None:
        return _lib

    lib_name = "libspeculative_decode.dll" if os.name == "nt" else "libspeculative_decode.so"

    # Try multiple paths
    possible_paths = [
        Path(__file__).parent.parent.parent.parent / "plugins" / "common" / lib_name,
        Path(__file__).parent / lib_name,
        Path(__file__).parent.parent / "lib" / lib_name,
    ]

    lib_path = None
    for path in possible_paths:
        if path.exists():
            lib_path = path
            break

    if lib_path is None:
        raise RuntimeError(
            f"\n{'=' * 70}\n"
            f"=== SPECULATIVE DECODE ERROR - DLL NAO ENCONTRADA            ===\n"
            f"{'=' * 70}\n"
            f"\n"
            f"Required DLL not found: {lib_name}\n"
            f"\n"
            f"Searched paths:\n"
            f"  {possible_paths[0]}\n"
            f"  {possible_paths[1]}\n"
            f"  {possible_paths[2]}\n"
            f"\n"
            f"This DLL is REQUIRED for Speculative Decoding functionality.\n"
            f"Cannot continue without Speculative Decoding optimization.\n"
            f"\n"
            f"How to resolve:\n"
            f"  1. Ensure all DLLs are in:\n"
            f"     {os.path.dirname(possible_paths[0])}\n"
            f"  2. Run build script: python scripts/build_dlls.py\n"
            f"  3. Check that C++ build completed successfully\n"
            f"\n"
            f"{'=' * 70}\n"
        )

    try:
        _lib = ctypes.CDLL(str(lib_path))
        _setup_function_signatures(_lib)
        return _lib
    except OSError as e:
        raise RuntimeError(
            f"\n{'=' * 70}\n"
            f"=== SPECULATIVE DECODE ERROR - FALHA AO CARREGAR DLL         ===\n"
            f"{'=' * 70}\n"
            f"\n"
            f"Failed to load Speculative Decode DLL\n"
            f"\n"
            f"Path: {lib_path}\n"
            f"Error: {e}\n"
            f"\n"
            f"This DLL is REQUIRED for Speculative Decoding functionality.\n"
            f"Cannot continue without Speculative Decoding optimization.\n"
            f"\n"
            f"How to resolve:\n"
            f"  1. Check if DLL is corrupted - rebuild if necessary\n"
            f"  2. Ensure all dependencies are installed\n"
            f"  3. Run: python scripts/build_dlls.py\n"
            f"\n"
            f"{'=' * 70}\n"
        )


def _get_library() -> ctypes.CDLL:
    """Get library instance - SEM FALLBACK."""
    return _load_library()


def _setup_function_signatures(lib: ctypes.CDLL) -> None:
    """Setup C++ function signatures for ctypes."""

    # generate_draft_tokens
    lib.generate_draft_tokens.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # draft_logits
        ctypes.c_int,  # num_draft
        ctypes.c_int,  # vocab_size
        ctypes.POINTER(ctypes.c_int),  # draft_tokens
    ]
    lib.generate_draft_tokens.restype = None

    # generate_draft_tokens_sampled
    lib.generate_draft_tokens_sampled.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # draft_logits
        ctypes.c_int,  # num_draft
        ctypes.c_int,  # vocab_size
        ctypes.c_float,  # temperature
        ctypes.POINTER(ctypes.c_int),  # draft_tokens
    ]
    lib.generate_draft_tokens_sampled.restype = None

    # verify_draft_tokens
    lib.verify_draft_tokens.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # target_probs
        ctypes.POINTER(ctypes.c_float),  # draft_probs
        ctypes.POINTER(ctypes.c_int),  # draft_tokens
        ctypes.c_int,  # num_draft
        ctypes.c_int,  # vocab_size
        ctypes.POINTER(ctypes.c_int),  # accepted_tokens
        ctypes.POINTER(ctypes.c_int),  # accepted_mask
    ]
    lib.verify_draft_tokens.restype = ctypes.c_int

    # batch_verify_draft_tokens
    lib.batch_verify_draft_tokens.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # target_probs
        ctypes.POINTER(ctypes.c_float),  # draft_probs
        ctypes.POINTER(ctypes.c_int),  # draft_tokens
        ctypes.c_int,  # batch
        ctypes.c_int,  # num_draft
        ctypes.c_int,  # vocab_size
        ctypes.POINTER(ctypes.c_int),  # accepted_counts
    ]
    lib.batch_verify_draft_tokens.restype = None

    # estimate_speedup
    lib.estimate_speedup.argtypes = [
        ctypes.POINTER(ctypes.c_int),  # accepted_counts
        ctypes.c_int,  # num_sequences
        ctypes.c_float,  # draft_cost
    ]
    lib.estimate_speedup.restype = ctypes.c_float

    # get_speculative_version
    lib.get_speculative_version.argtypes = []
    lib.get_speculative_version.restype = ctypes.c_char_p


def generate_draft_tokens(
    draft_logits: List[float], num_draft: int, vocab_size: int
) -> List[int]:
    """
    Generate draft tokens using greedy decoding - SEM FALLBACK.

    Args:
        draft_logits: Draft model logits [num_draft, vocab_size] (flattened)
        num_draft: Number of draft positions
        vocab_size: Vocabulary size

    Returns:
        Draft tokens [num_draft]

    Raises:
        RuntimeError: Se DLL nao estiver disponivel
    """
    lib = _get_library()  # SEM FALLBACK
    draft_tokens = [0] * num_draft

    logits_array = (ctypes.c_float * len(draft_logits))(*draft_logits)
    tokens_array = (ctypes.c_int * num_draft)(*draft_tokens)

    lib.generate_draft_tokens(logits_array, num_draft, vocab_size, tokens_array)

    return list(tokens_array)


def generate_draft_tokens_sampled(
    draft_logits: List[float],
    num_draft: int,
    vocab_size: int,
    temperature: float = 1.0,
) -> List[int]:
    """
    Generate draft tokens using sampling - SEM FALLBACK.

    Args:
        draft_logits: Draft model logits [num_draft, vocab_size]
        num_draft: Number of draft positions
        vocab_size: Vocabulary size
        temperature: Sampling temperature

    Returns:
        Draft tokens [num_draft]

    Raises:
        RuntimeError: Se DLL nao estiver disponivel
    """
    lib = _get_library()  # SEM FALLBACK
    draft_tokens = [0] * num_draft

    logits_array = (ctypes.c_float * len(draft_logits))(*draft_logits)
    tokens_array = (ctypes.c_int * num_draft)(*draft_tokens)

    lib.generate_draft_tokens_sampled(
        logits_array, num_draft, vocab_size, temperature, tokens_array
    )

    return list(tokens_array)


def verify_draft_tokens(
    target_probs: List[float],
    draft_probs: List[float],
    draft_tokens: List[int],
    vocab_size: int,
) -> Tuple[int, List[int], List[bool]]:
    """
    Verify draft tokens against target model - SEM FALLBACK.

    Args:
        target_probs: Target model probabilities [num_draft, vocab_size]
        draft_probs: Draft model probabilities [num_draft, vocab_size]
        draft_tokens: Draft tokens [num_draft]
        vocab_size: Vocabulary size

    Returns:
        Tuple of (num_accepted, accepted_tokens, accepted_mask)

    Raises:
        RuntimeError: Se DLL nao estiver disponivel
    """
    lib = _get_library()  # SEM FALLBACK
    num_draft = len(draft_tokens)
    accepted_tokens = [0] * num_draft
    accepted_mask = [0] * num_draft

    target_array = (ctypes.c_float * len(target_probs))(*target_probs)
    draft_array = (ctypes.c_float * len(draft_probs))(*draft_probs)
    tokens_array = (ctypes.c_int * num_draft)(*draft_tokens)
    accepted_t_array = (ctypes.c_int * num_draft)(*accepted_tokens)
    accepted_m_array = (ctypes.c_int * num_draft)(*accepted_mask)

    num_accepted = lib.verify_draft_tokens(
        target_array,
        draft_array,
        tokens_array,
        num_draft,
        vocab_size,
        accepted_t_array,
        accepted_m_array,
    )

    return (num_accepted, list(accepted_t_array), [bool(x) for x in accepted_m_array])


def estimate_speedup(accepted_counts: List[int], draft_cost: float = 0.2) -> float:
    """
    Estimate speedup from speculative decoding - SEM FALLBACK.

    Args:
        accepted_counts: Number of accepted tokens per sequence
        draft_cost: Cost of draft generation (relative to target)

    Returns:
        Estimated speedup factor

    Raises:
        RuntimeError: Se DLL nao estiver disponivel
    """
    lib = _get_library()  # SEM FALLBACK
    counts_array = (ctypes.c_int * len(accepted_counts))(*accepted_counts)
    return lib.estimate_speedup(counts_array, len(accepted_counts), draft_cost)


def get_version() -> str:
    """Get speculative decode library version."""
    lib = _get_library()
    version = lib.get_speculative_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = [
    "generate_draft_tokens",
    "generate_draft_tokens_sampled",
    "verify_draft_tokens",
    "estimate_speedup",
    "get_version",
]
