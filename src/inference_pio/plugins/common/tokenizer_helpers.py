"""
Tokenizer Helpers - Python Wrapper

Provides BPE merge application and vocabulary lookup.

Usage:
    from inference_pio.plugins.common import tokenizer_helpers

    # Lookup token
    token_id = tokenizer_helpers.lookup_token(vocab, token)

    # Apply BPE merges
    output_tokens = tokenizer_helpers.apply_bpe_merges(tokens, merges)
"""

import ctypes
from pathlib import Path
from typing import List, Optional

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    global _lib
    if _lib is not None:
        return _lib

    possible_names = [
        "libtokenizer_helpers.dll",
        "libtokenizer_helpers.so",
        "tokenizer_helpers.dll",
        "tokenizer_helpers.so",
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
    lib.lookup_token.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_char_p]
    lib.lookup_token.restype = ctypes.c_int

    lib.apply_bpe_merges.argtypes = [
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int,
    ]
    lib.apply_bpe_merges.restype = None

    # decode_tokens
    lib.decode_tokens.argtypes = [
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.decode_tokens.restype = ctypes.c_int

    # decode_token (single)
    lib.decode_token.argtypes = [
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.decode_token.restype = ctypes.c_int

    lib.get_tokenizer_helpers_version.argtypes = []
    lib.get_tokenizer_helpers_version.restype = ctypes.c_char_p


def lookup_token(vocab: List[str], token: str) -> int:
    """Look up a token in vocabulary and return its ID."""
    lib = _get_library()
    if lib is not None:
        vocab_array = (ctypes.c_char_p * len(vocab))(*[v.encode("utf-8") for v in vocab])
        token_bytes = token.encode("utf-8")
        return lib.lookup_token(vocab_array, len(vocab), token_bytes)
    return _lookup_token_python(vocab, token)


def lookup_tokens(vocab: List[str], tokens: List[str]) -> List[int]:
    """Look up multiple tokens and return their IDs."""
    return [lookup_token(vocab, t) for t in tokens]


def apply_bpe_merges(tokens: List[str], merges: List[str]) -> List[str]:
    """Apply BPE merges to tokens."""
    lib = _get_library()
    if lib is not None:
        tokens_array = (ctypes.c_char_p * len(tokens))(*[t.encode("utf-8") for t in tokens])
        merges_array = (ctypes.c_char_p * len(merges))(*[m.encode("utf-8") for m in merges])
        output_size = 512
        output_tokens = [ctypes.create_string_buffer(output_size) for _ in range(len(tokens))]
        output_array = (ctypes.c_char_p * len(output_tokens))(
            *[ctypes.cast(o, ctypes.c_char_p) for o in output_tokens]
        )

        lib.apply_bpe_merges(
            tokens_array, len(tokens), merges_array, len(merges), output_array, output_size
        )

        return [o.value.decode("utf-8") for o in output_tokens]
    else:
        return _apply_bpe_merges_python(tokens, merges)


def decode_tokens(vocab: List[str], token_ids: List[int]) -> str:
    """
    Decode token IDs to string using vocabulary.

    Args:
        vocab: Vocabulary list (index -> token string)
        token_ids: List of token IDs to decode

    Returns:
        Decoded text string
    """
    lib = _get_library()
    if lib is not None:
        vocab_array = (ctypes.c_char_p * len(vocab))(*[v.encode("utf-8") for v in vocab])
        ids_array = (ctypes.c_int * len(token_ids))(*token_ids)
        output_size = 8192  # Max output size
        output_buffer = ctypes.create_string_buffer(output_size)

        result = lib.decode_tokens(
            vocab_array, len(vocab), ids_array, len(token_ids), output_buffer, output_size
        )
        if result == 0:
            return output_buffer.value.decode("utf-8", errorrs="replace")

    return _decode_tokens_python(vocab, token_ids)


def decode_token(vocab: List[str], token_id: int) -> str:
    """
    Decode single token ID to string.

    Args:
        vocab: Vocabulary list
        token_id: Token ID to decode

    Returns:
        Decoded token string
    """
    lib = _get_library()
    if lib is not None:
        vocab_array = (ctypes.c_char_p * len(vocab))(*[v.encode("utf-8") for v in vocab])
        output_size = 512
        output_buffer = ctypes.create_string_buffer(output_size)

        result = lib.decode_token(vocab_array, len(vocab), token_id, output_buffer, output_size)
        if result == 0:
            return output_buffer.value.decode("utf-8", errorrs="replace")

    return _decode_token_python(vocab, token_id)


def _lookup_token_python(vocab: List[str], token: str) -> int:
    """Pure Python token lookup."""
    for i, v in enumerate(vocab):
        if v == token:
            return i
    return -1


def _apply_bpe_merges_python(tokens: List[str], merges: List[str]) -> List[str]:
    """Pure Python BPE merge application."""
    output = list(tokens)

    for merge in merges:
        parts = merge.split(" ")
        if len(parts) != 2:
            continue
        token_a, token_b = parts
        merged = token_a + token_b

        for i in range(len(output)):
            if token_a in output[i]:
                output[i] = output[i].replace(token_a + token_b, merged)

    return output


def _decode_token_python(vocab: List[str], token_id: int) -> str:
    """Pure Python single token decode."""
    if 0 <= token_id < len(vocab):
        return vocab[token_id]
    return ""


def _decode_tokens_python(vocab: List[str], token_ids: List[int]) -> str:
    """Pure Python token decoding."""
    result = []
    for token_id in token_ids:
        if 0 <= token_id < len(vocab):
            token = vocab[token_id]
            # Replace Ġ with space (GPT-2 style)
            token = token.replace("Ġ", " ")
            result.append(token)
    return "".join(result)


def get_version() -> str:
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallback)"
    version = lib.get_tokenizer_helpers_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = [
    "lookup_token",
    "lookup_tokens",
    "apply_bpe_merges",
    "decode_tokens",
    "decode_token",
    "get_version",
]
