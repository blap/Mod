#!/usr/bin/env python3
"""
Sampling Operations - Core Module

Provides efficient sampling operations for token generation.
This is the core generic module that wraps plugins/common/sampling_ops.py.

Features:
- Argmax: Greedy decoding
- Multinomial: Probability sampling
- Top-K: Top-k filtering
- Top-P: Nucleus sampling
- Repetition Penalty

Usage:
    from inference_pio.core.ops import SamplingOps, sample_tokens

    # Use class-based API
    sampler = SamplingOps()
    token = sampler.argmax(logits)

    # Or use functional API
    token = sample_tokens(logits, strategy="argmax")
"""

import random
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Union


class SamplingStrategy(Enum):
    """Sampling strategy enumeration."""

    ARGMAX = "argmax"
    MULTINOMIAL = "multinomial"
    TOP_K = "top_k"
    TOP_P = "top_p"
    TOP_K_TOP_P = "top_k_top_p"


@dataclass
class SamplingConfig:
    """Sampling configuration dataclass."""

    strategy: SamplingStrategy = SamplingStrategy.ARGMAX
    temperature: float = 1.0
    top_k: int = 50
    top_p: float = 0.9
    repetition_penalty: float = 1.0
    seed: Optional[int] = None


class SamplingOps:
    """
    Sampling operations for token generation.

    Provides various sampling strategies for selecting tokens from
    probability distributions during text generation.

    Example:
        >>> sampler = SamplingOps()
        >>> token = sampler.argmax(logits)
        >>>
        >>> # Configure sampling
        >>> sampler.config = SamplingConfig(
        ...     strategy=SamplingStrategy.TOP_K_TOP_P,
        ...     top_k=50,
        ...     top_p=0.9
        ... )
        >>> token = sampler.sample(logits)
    """

    def __init__(self, config: Optional[SamplingConfig] = None):
        """
        Initialize sampling operations.

        Args:
            config: Optional sampling configuration
        """
        self.config = config or SamplingConfig()
        self._try_import_cpp()

    def _try_import_cpp(self) -> None:
        """Try to import C++ sampling ops for performance."""
        try:
            from inference_pio.models.qwen3_vl_2b.ops import sampling_ops as cpp_sampling

            self._cpp = cpp_sampling
            self._has_cpp = True
        except Exception:
            self._cpp = None
            self._has_cpp = False

    def argmax(self, logits: List[float]) -> int:
        """
        Argmax: Find index of maximum value (greedy decoding).

        Args:
            logits: Input logits/probabilities array

        Returns:
            Index of maximum value
        """
        if self._has_cpp and self._cpp:
            return self._cpp.argmax(logits)
        return self._argmax_python(logits)

    def multinomial(self, probs: List[float], seed: Optional[int] = None) -> int:
        """
        Multinomial sampling from probabilities.

        Args:
            probs: Probability array (should sum to 1.0)
            seed: Optional random seed

        Returns:
            Sampled token index
        """
        if self._has_cpp and self._cpp:
            if seed is not None:
                return self._cpp.multinomial_sample(probs, seed)
            return self._cpp.multinomial_sample(probs)
        return self._multinomial_sample_python(probs)

    def top_k(self, probs: List[float], k: int) -> int:
        """
        Top-K multinomial sampling.

        Args:
            probs: Probability array
            k: Number of top tokens to consider

        Returns:
            Sampled token index
        """
        if self._has_cpp and self._cpp:
            return self._cpp.topk_multinomial_sample(probs, k)
        return self._topk_multinomial_sample_python(probs, k)

    def top_p(self, probs: List[float], p: float) -> int:
        """
        Top-P (Nucleus) sampling.

        Args:
            probs: Probability array
            p: Cumulative probability threshold (0.0 to 1.0)

        Returns:
            Sampled token index
        """
        if self._has_cpp and self._cpp:
            return self._cpp.top_p_sampling(probs, p)
        return self._top_p_sampling_python(probs, p)

    def top_k_top_p(self, probs: List[float], k: int, p: float) -> int:
        """
        Combined Top-K and Top-P sampling.

        Args:
            probs: Probability array
            k: Top-k value
            p: Top-p value

        Returns:
            Sampled token index
        """
        if self._has_cpp and self._cpp:
            return self._cpp.topk_top_p_sampling(probs, k, p)
        return self._topk_top_p_sampling_python(probs, k, p)

    def sample(
        self,
        logits: List[float],
        strategy: Optional[SamplingStrategy] = None,
        temperature: Optional[float] = None,
    ) -> int:
        """
        Sample token using configured strategy.

        Args:
            logits: Input logits
            strategy: Override sampling strategy
            temperature: Override temperature

        Returns:
            Sampled token index
        """
        # Apply temperature
        temp = temperature or self.config.temperature
        if temp != 1.0 and temp > 0:
            logits = self._apply_temperature(logits, temp)

        # Convert to probabilities
        probs = self._softmax(logits)

        # Select strategy
        strat = strategy or self.config.strategy

        if strat == SamplingStrategy.ARGMAX:
            return self.argmax(probs)
        elif strat == SamplingStrategy.MULTINOMIAL:
            return self.multinomial(probs, self.config.seed)
        elif strat == SamplingStrategy.TOP_K:
            return self.top_k(probs, self.config.top_k)
        elif strat == SamplingStrategy.TOP_P:
            return self.top_p(probs, self.config.top_p)
        elif strat == SamplingStrategy.TOP_K_TOP_P:
            return self.top_k_top_p(probs, self.config.top_k, self.config.top_p)
        else:
            return self.argmax(probs)

    def apply_repetition_penalty(
        self, logits: List[float], generated_tokens: List[int], penalty: Optional[float] = None
    ) -> List[float]:
        """
        Apply repetition penalty to logits.

        Args:
            logits: Input logits
            generated_tokens: Previously generated token IDs
            penalty: Penalty value (1.0 = no penalty)

        Returns:
            Modified logits
        """
        if self._has_cpp and self._cpp:
            pen = penalty or self.config.repetition_penalty
            return self._cpp.apply_repetition_penalty(logits, generated_tokens, pen)
        return self._apply_repetition_penalty_python(logits, generated_tokens, penalty or 1.0)

    def _apply_temperature(self, logits: List[float], temperature: float) -> List[float]:
        """Apply temperature scaling to logits."""
        if temperature == 1.0:
            return logits
        return [x / temperature for x in logits]

    def _softmax(self, logits: List[float]) -> List[float]:
        """Compute softmax probabilities."""
        import math

        # Subtract max for numerical stability
        max_logit = max(logits)
        exp_logits = [math.exp(x - max_logit) for x in logits]
        sum_exp = sum(exp_logits)
        return [e / sum_exp for e in exp_logits]

    def _argmax_python(self, logits: List[float]) -> int:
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

    def _multinomial_sample_python(self, probs: List[float]) -> int:
        """Pure Python multinomial sampling."""
        r = random.random()
        cumsum = 0.0
        for i, p in enumerate(probs):
            cumsum += p
            if r <= cumsum:
                return i
        return len(probs) - 1

    def _topk_multinomial_sample_python(self, probs: List[float], k: int) -> int:
        """Pure Python top-k sampling."""
        if k <= 0:
            return self._multinomial_sample_python(probs)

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

    def _top_p_sampling_python(self, probs: List[float], p: float) -> int:
        """Pure Python top-p sampling."""
        # Clamp p
        p = max(0.01, min(1.0, p))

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

    def _topk_top_p_sampling_python(
        self, probs: List[float], k: int, p: float
    ) -> int:
        """Pure Python combined top-k + top-p sampling."""
        # Clamp values
        k = max(1, min(k, len(probs)))
        p = max(0.01, min(1.0, p))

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
        self, logits: List[float], generated_tokens: List[int], penalty: float
    ) -> List[float]:
        """Pure Python repetition penalty."""
        if penalty == 1.0 or not generated_tokens:
            return list(logits)

        # Clamp penalty
        penalty = max(0.1, min(10.0, penalty))
        inv_penalty = 1.0 / penalty

        result = list(logits)
        for token_id in set(generated_tokens):
            if 0 <= token_id < len(result):
                if result[token_id] > 0:
                    result[token_id] *= inv_penalty
                else:
                    result[token_id] *= penalty

        return result

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"SamplingOps(strategy={self.config.strategy.value}, "
            f"temperature={self.config.temperature}, "
            f"top_k={self.config.top_k}, "
            f"top_p={self.config.top_p}, "
            f"cpp_backend={self._has_cpp})"
        )


# Functional API


def sample_tokens(
    logits: List[float],
    strategy: str = "argmax",
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.0,
    seed: Optional[int] = None,
) -> int:
    """
    Functional API for sampling tokens.

    Args:
        logits: Input logits
        strategy: Sampling strategy ("argmax", "multinomial", "top_k", "top_p", "top_k_top_p")
        temperature: Temperature for scaling
        top_k: Top-k value
        top_p: Top-p value
        repetition_penalty: Repetition penalty
        seed: Random seed

    Returns:
        Sampled token index
    """
    config = SamplingConfig(
        strategy=SamplingStrategy(strategy),
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        seed=seed,
    )
    sampler = SamplingOps(config)
    return sampler.sample(logits)


def argmax(logits: List[float]) -> int:
    """Argmax sampling."""
    return SamplingOps().argmax(logits)


def multinomial(probs: List[float], seed: Optional[int] = None) -> int:
    """Multinomial sampling."""
    return SamplingOps().multinomial(probs, seed)


def top_k(probs: List[float], k: int) -> int:
    """Top-k sampling."""
    return SamplingOps().top_k(probs, k)


def top_p(probs: List[float], p: float) -> int:
    """Top-p sampling."""
    return SamplingOps().top_p(probs, p)


def top_k_top_p(probs: List[float], k: int, p: float) -> int:
    """Combined top-k + top-p sampling."""
    return SamplingOps().top_k_top_p(probs, k, p)


# Singleton
_sampling_ops: Optional[SamplingOps] = None


def get_sampling_ops() -> SamplingOps:
    """Get or create sampling ops singleton."""
    global _sampling_ops
    if _sampling_ops is None:
        _sampling_ops = SamplingOps()
    return _sampling_ops


__all__ = [
    "SamplingOps",
    "SamplingStrategy",
    "SamplingConfig",
    "sample_tokens",
    "argmax",
    "multinomial",
    "top_k",
    "top_p",
    "top_k_top_p",
    "get_sampling_ops",
]
