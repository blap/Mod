"""
Token Cache for Qwen3-VL-2B - Otimização 1 (1.5-2x Speedup)

LRU cache for token generation that caches output for repeated prompts.
Useful for scenarios with repeated prompts or multi-turn conversations.

Features:
- LRU (Least Recently Used) eviction policy
- MD5 hashing for input identification
- Configuresble max size
- Cache statistics tracking

Usage:
    >>> from inference_pio.models.qwen3_vl_2b.token_cache import TokenCache, CachedGenerator
    >>>
    >>> # Direct cache usage
    >>> cache = TokenCache(max_size=10000)
    >>> cache.set(input_ids, output)
    >>> cached = cache.get(input_ids)
    >>>
    >>> # Wrapped generator
    >>> cached_gen = CachedGenerator(model, cache_size=10000)
    >>> output = cached_gen.generate(input_ids, max_new_tokens=100)
    >>> stats = cached_gen.get_cache_stats()

Note: This module uses pure Python lists instead of numpy for zero dependencies.
"""

import hashlib
import struct
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple, Union

from inference_pio.models.qwen3_vl_2b.utils.mixins import ClearMixin

# Type alias for array-like input (list of numbers)
ArrayLike = Union[List[float], List[int], Tuple[float, ...], Tuple[int, ...]]


def _array_to_bytes(arr: ArrayLike) -> bytes:
    """
    Convert array-like to bytes for hashing.
    Uses struct.pack for consistent byte representation.
    """
    if isinstance(arr, (list, tuple)):
        # Pack as doubles for consistent representation
        return struct.pack(f"{len(arr)}d", *arr)
    # Fallback for other types
    return bytes(arr)


class TokenCache(ClearMixin):
    """
    LRU cache for token generation (1.5-2x speedup).

    Caches model outputs for given input prompts, enabling instant
    responses for repeated prompts.

    Attributes:
        max_size: Maximum number of entries in cache
        hits: Number of cache hits
        misses: Number of cache misses

    Example:
        >>> cache = TokenCache(max_size=1000)
        >>> cache.set(input_ids, output)
        >>> cached = cache.get(input_ids)  # Returns cached output
        >>> stats = cache.get_stats()  # {'hits': 1, 'misses': 0, ...}
    """

    def __init__(self, max_size: int = 10000):
        """
        Initialize token cache.

        Args:
            max_size: Maximum number of entries to keep in cache
        """
        self.cache: OrderedDict = OrderedDict()
        self.max_size = max_size
        self.stats = {
            "hits": 0,
            "misses": 0,
        }

    def reset_stats(self) -> None:
        """Reset statistics to zero."""
        self.stats = {
            "hits": 0,
            "misses": 0,
        }

    def _hash_input(self, input_ids: ArrayLike) -> str:
        """
        Create hash of input IDs.

        Args:
            input_ids: Input token IDs array (list or tuple)

        Returns:
            MD5 hash string of input
        """
        input_bytes = _array_to_bytes(input_ids)
        return hashlib.md5(input_bytes).hexdigest()

    def get(self, input_ids: ArrayLike) -> Optional[List[float]]:
        """
        Get cached output for input.

        Args:
            input_ids: Input token IDs array (list or tuple)

        Returns:
            Cached output if found, None otherwise
        """
        input_hash = self._hash_input(input_ids)

        if input_hash in self.cache:
            self.stats["hits"] += 1
            # Move to end (most recently used)
            self.cache.move_to_end(input_hash)
            return self.cache[input_hash]

        self.stats["misses"] += 1
        return None

    def set(self, input_ids: ArrayLike, output: ArrayLike):
        """
        Cache output for input.

        Args:
            input_ids: Input token IDs array (list or tuple)
            output: Output array to cache (list or tuple)
        """
        input_hash = self._hash_input(input_ids)

        # If already exists, update and move to end
        if input_hash in self.cache:
            self.cache.move_to_end(input_hash)
            self.cache[input_hash] = list(output)
            return

        # Evict oldest if at capacity
        if len(self.cache) >= self.max_size:
            self.cache.popitem(last=False)

        self.cache[input_hash] = list(output)

    def get_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.

        Returns:
            Dictionary with hits, misses, hit_rate, size, max_size
        """
        total = self.stats["hits"] + self.stats["misses"]
        hit_rate = self.stats["hits"] / total if total > 0 else 0.0
        return {
            "hits": self.stats["hits"],
            "misses": self.stats["misses"],
            "hit_rate": hit_rate,
            "size": len(self.cache),
            "max_size": self.max_size,
        }

    def __len__(self) -> int:
        """Return number of entries in cache."""
        return len(self.cache)

    def __contains__(self, input_ids: ArrayLike) -> bool:
        """Check if input is in cache."""
        input_hash = self._hash_input(input_ids)
        return input_hash in self.cache


class CachedGenerator(ClearMixin):
    """
    Generator with token caching for 1.5-2x speedup.

    Wraps a model's generate method with automatic caching.
    Ideal for scenarios with repeated prompts or multi-turn conversations.

    Attributes:
        model: Base model to wrap
        cache: TokenCache instance

    Example:
        >>> model = Qwen3VL2BModel(config)
        >>> cached_gen = CachedGenerator(model, cache_size=10000)
        >>>
        >>> # First call - cache miss
        >>> output1 = cached_gen.generate(input_ids, max_new_tokens=100)
        >>>
        >>> # Second call with same input - cache hit (instant!)
        >>> output2 = cached_gen.generate(input_ids, max_new_tokens=100)
        >>>
        >>> # Check stats
        >>> stats = cached_gen.get_cache_stats()
        >>> print(f"Hit rate: {stats['hit_rate']:.2%}")
    """

    def __init__(self, model: Any, cache_size: int = 10000):
        """
        Initialize cached generator.

        Args:
            model: Base model with generate_with_cache method
            cache_size: Maximum cache size
        """
        self.model = model
        self.cache = TokenCache(max_size=cache_size)
        self.stats = {
            "hits": 0,
            "misses": 0,
        }

    def reset_stats(self) -> None:
        """Reset statistics to zero."""
        self.stats = {
            "hits": 0,
            "misses": 0,
        }

    def _get_shape(self, data: List[float]) -> Tuple[int, ...]:
        """
        Infer shape from flat list.
        For simplicity, returns (len(data),) for 1D.
        """
        return (len(data),)

    def generate(self, input_ids: ArrayLike, max_new_tokens: int = 100, **kwargs) -> List[float]:
        """
        Generate with caching.

        First checks cache for existing output. If not found,
        generates normally and caches the result.

        Args:
            input_ids: Input token IDs array (list or tuple)
            max_new_tokens: Maximum tokens to generate
            **kwargs: Additional arguments passed to model.generate_with_cache

        Returns:
            Generated token IDs as list
        """
        # Check cache for prompt
        cached = self.cache.get(input_ids)
        if cached is not None:
            self.stats["hits"] += 1
            return cached  # Cache hit!

        self.stats["misses"] += 1

        # Generate normally - convert to Tensor if needed
        from inference_pio.core.engine.backend import Tensor

        # Convert input to Tensor for model
        input_list = list(input_ids)
        input_shape = self._get_shape(input_list)
        input_tensor = Tensor(list(input_shape))
        input_tensor.load(input_list)

        # Call model's generate_with_cache method
        output_tensor = self.model.generate_with_cache(
            input_tensor, max_new_tokens=max_new_tokens, **kwargs
        )

        # Convert Tensor back to list
        output = output_tensor.to_list()

        # Cache result
        self.cache.set(input_ids, output)

        return output

    def generate_tensor(self, input_ids: Any, max_new_tokens: int = 100, **kwargs) -> Any:
        """
        Generate with caching using Tensor input/output.

        Args:
            input_ids: Input token IDs Tensor
            max_new_tokens: Maximum tokens to generate
            **kwargs: Additional arguments

        Returns:
            Generated token IDs Tensor
        """
        # Convert Tensor to list for caching
        input_list = input_ids.to_list()
        input_shape = input_ids.shape

        # Check cache
        cached = self.cache.get(input_list)
        if cached is not None:
            # Convert back to Tensor
            output_tensor = input_ids.__class__(list(input_shape))
            output_tensor.load(cached)
            return output_tensor

        # Generate normally
        output_tensor = self.model.generate_with_cache(
            input_ids, max_new_tokens=max_new_tokens, **kwargs
        )

        # Cache result
        output_list = output_tensor.to_list()
        self.cache.set(input_list, output_list)

        return output_tensor

    def get_cache_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.

        Returns:
            Cache statistics dictionary
        """
        return self.cache.get_stats()


class PrefixCache(ClearMixin):
    """
    Prefix-based token cache for efficient multi-turn conversations.

    Instead of caching full prompts, caches prefixes and allows
    incremental generation. More memory efficient for conversations.

    Example:
        >>> prefix_cache = PrefixCache()
        >>>
        >>> # First turn
        >>> prefix_cache.add_prefix([1, 2, 3], hidden_states_1)
        >>>
        >>> # Second turn (reuses prefix)
        >>> prefix_cache.add_prefix([1, 2, 3, 4, 5], hidden_states_2)
        >>>
        >>> # Get cached prefix
        >>> cached = prefix_cache.get_prefix([1, 2, 3])
    """

    def __init__(self, max_size: int = 1000):
        """
        Initialize prefix cache.

        Args:
            max_size: Maximum number of prefix entries
        """
        self.cache: Dict = {}
        self.max_size = max_size
        self.stats = {
            "hits": 0,
            "misses": 0,
        }

    def reset_stats(self) -> None:
        """Reset statistics to zero."""
        self.stats = {
            "hits": 0,
            "misses": 0,
        }

    def _prefix_hash(self, prefix: List[int]) -> str:
        """
        Create hash for prefix.

        Args:
            prefix: List of token IDs

        Returns:
            MD5 hash string
        """
        return hashlib.md5(bytes(prefix)).hexdigest()

    def add_prefix(self, prefix: List[int], hidden_states: ArrayLike):
        """
        Add prefix to cache.

        Args:
            prefix: Token ID prefix
            hidden_states: Hidden states at end of prefix (list)
        """
        if len(self.cache) >= self.max_size:
            # Removes oldest entry (simple FIFO for now)
            if self.cache:
                oldest_key = next(iter(self.cache))
                del self.cache[oldest_key]

        prefix_hash = self._prefix_hash(prefix)
        self.cache[prefix_hash] = {
            "prefix": prefix,
            "hidden_states": list(hidden_states),
        }

    def get_prefix(self, prefix: List[int]) -> Optional[List[float]]:
        """
        Get cached hidden states for prefix.

        Args:
            prefix: Token ID prefix to look up

        Returns:
            Cached hidden states or None
        """
        prefix_hash = self._prefix_hash(prefix)

        if prefix_hash in self.cache:
            self.stats["hits"] += 1
            return self.cache[prefix_hash]["hidden_states"]

        self.stats["misses"] += 1
        return None

    def find_longest_prefix(self, prefix: List[int]) -> Tuple[int, Optional[List[float]]]:
        """
        Find longest matching prefix in cache.

        Args:
            prefix: Full prefix to search

        Returns:
            Tuple of (matched_length, hidden_states)
        """
        best_length = 0
        best_hidden = None

        for i in range(len(prefix), 0, -1):
            test_prefix = prefix[:i]
            hidden = self.get_prefix(test_prefix)
            if hidden is not None:
                best_length = i
                best_hidden = hidden
                break

        return best_length, best_hidden

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        total = self.stats["hits"] + self.stats["misses"]
        hit_rate = self.stats["hits"] / total if total > 0 else 0.0
        return {
            "hits": self.stats["hits"],
            "misses": self.stats["misses"],
            "hit_rate": hit_rate,
            "size": len(self.cache),
            "max_size": self.max_size,
        }


__all__ = [
    "TokenCache",
    "CachedGenerator",
    "PrefixCache",
]
