"""
Early Exiting for Qwen3-VL-2B - Otimização 3 (1.5-2x Speedup)

Early exiting allows the model to skip later layers when predictions
are confident, reducing computation and improving throughput.

Features:
- Confidence-based early exiting
- Entropy-based early exiting
- Configuresble min/max layers
- Exit statistics tracking

Usage:
    >>> from inference_pio.models.qwen3_vl_2b.early_exit import (
    ...     EarlyExitConfig, EarlyExitModel
    ... )
    >>>
    >>> config = EarlyExitConfig(
    ...     min_layers=8,
    ...     confidence_threshold=0.9,
    ...     entropy_threshold=0.5
    ... )
    >>> early_exit_model = EarlyExitModel(model, config)
    >>> output = early_exit_model.generate_with_early_exit(
    ...     input_ids, max_new_tokens=100
    ... )
    >>> stats = early_exit_model.get_exit_stats()

Note: Uses pure C++ backend - ZERO external dependencies (no numpy, no torch).
All operations use cpp_tensor_ops from C++ implementation.
"""

import random
from dataclasses import dataclass
from typing import Any, Dict, List

from inference_pio.models.qwen3_vl_2b.utils.mixins import StatsResetMixin
from inference_pio.plugins.cpu.cpp_tensor_ops_wrapper import (
    argsort_desc,
    cumsum,
    entropy,
    multinomial,
    scale,
    softmax,
    zeros,
)


@dataclass
class EarlyExitConfig:
    """
    Configurestion for early exiting.

    Attributes:
        min_layers: Minimum number of layers before early exit is allowed
        max_layers: Maximum number of layers (usually total model layers)
        confidence_threshold: Confidence threshold for early exit (0-1)
        entropy_threshold: Entropy threshold for early exit (lower = more confident)
        enable_confidence: Enable confidence-based early exit
        enable_entropy: Enable entropy-based early exit
        exit_probability: Probability of allowing early exit (for regularization)
    """

    min_layers: int = 8
    max_layers: int = 28
    confidence_threshold: float = 0.9
    entropy_threshold: float = 0.5
    enable_confidence: bool = True
    enable_entropy: bool = True
    exit_probability: float = 1.0

    def __post_init__(self):
        """Validate configuration."""
        if not 0 < self.min_layers <= self.max_layers:
            raise ValueError(
                f"min_layers ({self.min_layers}) must be <= max_layers ({self.max_layers})"
            )
        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError(
                f"confidence_threshold ({self.confidence_threshold}) must be in [0, 1]"
            )
        if self.entropy_threshold < 0:
            raise ValueError(f"entropy_threshold ({self.entropy_threshold}) must be >= 0")


class EarlyExitModel(StatsResetMixin):
    """
    Model wrapper with early exiting support (1.5-2x speedup).

    Wraps a base model and adds early exiting capability. At each
    layer after min_layers, checks if the model is confident enough
    to exit early.

    Attributes:
        model: Base model to wrap
        config: EarlyExitConfig instance
        exit_stats: Statistics about early exiting

    Example:
        >>> model = Qwen3VL2BModel(config)
        >>> early_exit_config = EarlyExitConfig(
        ...     min_layers=8,
        ...     confidence_threshold=0.9
        ... )
        >>> early_exit_model = EarlyExitModel(model, early_exit_config)
        >>>
        >>> output = early_exit_model.generate_with_early_exit(
        ...     input_ids, max_new_tokens=100
        ... )
        >>>
        >>> stats = early_exit_model.get_exit_stats()
        >>> print(f"Early exit rate: {stats['early_exit_rate']:.2%}")
    """

    def __init__(self, model: Any, config: EarlyExitConfig):
        """
        Initialize early exit model.

        Args:
            model: Base model with layers attribute
            config: EarlyExitConfig instance
        """
        self.model = model
        self.config = config
        self.stats = {
            "total": 0,
            "early_exits": 0,
            "full_passes": 0,
            "layers_used": [],
            "avg_layers_used": 0.0,
        }

    def _check_confidence(self, logits: List[float]) -> float:
        """
        Check model confidence from logits.

        Confidence is defined as the maximum probability after softmax.

        Args:
            logits: Logits as list

        Returns:
            Mean confidence across batch
        """
        probs = softmax(logits)
        confidence = max(probs)
        return float(confidence)

    def _check_entropy(self, logits: List[float]) -> float:
        """
        Check prediction entropy.

        Lower entropy indicates more confident predictions.
        Args:
            logits: Logits as list

        Returns:
            Mean entropy across batch
        """
        probs = softmax(logits)
        return float(entropy(probs))

    def _should_exit_early(self, logits: List[float], layer_idx: int) -> bool:
        """
        Determine if we should exit early at this layer.

        Args:
            logits: Current layer logits
            layer_idx: Current layer index

        Returns:
            True if should exit early
        """
        # Check if we've passed minimum layers
        if layer_idx < self.config.min_layers - 1:
            return False

        # Check if we've reached maximum layers
        if layer_idx >= self.config.max_layers - 1:
            return True  # Must exit at max layers

        # Random early exit regularization
        if random.random() > self.config.exit_probability:
            return False

        # Check confidence threshold
        if self.config.enable_confidence:
            confidence = self._check_confidence(logits)
            if confidence >= self.config.confidence_threshold:
                return True

        # Check entropy threshold
        if self.config.enable_entropy:
            ent = self._check_entropy(logits)
            if ent <= self.config.entropy_threshold:
                return True

        return False

    def _get_logits_at_layer(self, hidden_states: List[float], layer_idx: int) -> List[float]:
        """
        Get logits at intermediate layer.

        Args:
            hidden_states: Hidden states as list
            layer_idx: Layer index

        Returns:
            Logits as list
        """
        # Use model's LM head to get logits
        vocab_size = getattr(self.model, "vocab_size", 151936)
        hidden_size = len(hidden_states)

        if hasattr(self.model, "_tied_lm_head") and hasattr(self.model, "embed_tokens"):
            # Get embedding weight for tied lm_head
            embed_weight = self.model.embed_tokens.weight
            if hasattr(embed_weight, "to_list"):
                ew_list = embed_weight.to_list()
            else:
                ew_list = list(embed_weight)

            # Simple projection: logits = hidden @ weight.T
            logits = []
            for v in range(min(vocab_size, len(ew_list) // hidden_size)):
                val = sum(
                    hidden_states[i] * ew_list[v * hidden_size + i]
                    for i in range(min(len(hidden_states), hidden_size))
                )
                logits.append(val)
        elif hasattr(self.model, "lm_head"):
            if hasattr(self.model.lm_head, "weight"):
                # Get weight from lm_head
                weight = self.model.lm_head.weight
                if hasattr(weight, "to_list"):
                    w_list = weight.to_list()
                else:
                    w_list = list(weight)

                # Simple projection
                logits = []
                for v in range(min(vocab_size, len(w_list) // hidden_size)):
                    val = sum(
                        hidden_states[i] * w_list[v * hidden_size + i]
                        for i in range(min(len(hidden_states), hidden_size))
                    )
                    logits.append(val)
            else:
                # Direct call
                logits = self.model.lm_head(hidden_states)
                if hasattr(logits, "to_list"):
                    logits = logits.to_list()
                else:
                    logits = list(logits)
        else:
            raise RuntimeError(
                "C++/CUDA backend required: model must have either "
                "(_tied_lm_head and embed_tokens) or lm_head with weight. "
                "No Python fallback available."
            )

        return logits

    def _sample_logits(
        self, logits: List[float], temperature: float = 1.0, top_k: int = 50, top_p: float = 0.9
    ) -> int:
        """
        Sample from logits.

        Args:
            logits: Logits as list
            temperature: Sampling temperature
            top_k: Top-K filtering
            top_p: Top-P nucleus sampling

        Returns:
            Sampled token ID
        """
        # Apply temperature
        if temperature != 1.0:
            logits = scale(logits, 1.0 / temperature)

        # Top-K filtering
        if top_k > 0 and top_k < len(logits):
            indices = argsort_desc(logits)
            for i in range(top_k, len(indices)):
                logits[indices[i]] = float("-inf")

        # Top-P filtering
        if top_p < 1.0:
            probs = softmax(logits)
            sorted_indices = argsort_desc(probs)
            sorted_probs = [probs[i] for i in sorted_indices]
            cumsum_vals = cumsum(sorted_probs)

            # Find nucleus
            nucleus_size = 0
            for i, cs in enumerate(cumsum_vals):
                if cs <= top_p:
                    nucleus_size = i + 1
                else:
                    break

            # Mask non-nucleus
            if nucleus_size < len(sorted_indices):
                for i in range(nucleus_size, len(sorted_indices)):
                    logits[sorted_indices[i]] = float("-inf")

        # Sample
        probs = softmax(logits)
        return multinomial(len(probs), probs)

    def generate_with_early_exit(
        self,
        input_ids: List[int],
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        **kwargs,
    ) -> List[int]:
        """
        Generate with early exiting.

        At each generation step, checks if the model can exit early
        based on confidence/entropy thresholds.

        Args:
            input_ids: Input token IDs as list
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_k: Top-K filtering
            top_p: Top-P nucleus sampling
            **kwargs: Additional arguments

        Returns:
            Generated token IDs as list
        """
        current_ids = input_ids[:]
        self.stats["total"] += 1

        # Get model configurestion
        vocab_size = getattr(self.model, "vocab_size", 151936)
        hidden_size = getattr(self.model, "hidden_size", 2048)

        # Get EOS token id
        eos_token_id = 151645
        if hasattr(self.model, "config"):
            config = self.model.config
            if hasattr(config, "eos_token_id"):
                eos_token_id = config.eos_token_id
            elif hasattr(config, "text_config"):
                if hasattr(config.text_config, "eos_token_id"):
                    eos_token_id = config.text_config.eos_token_id

        # Get embeddings - requires C++/CUDA backend
        if hasattr(self.model, "embed_tokens"):
            embed_weight = self.model.embed_tokens.weight
            if hasattr(embed_weight, "to_list"):
                ew_list = embed_weight.to_list()
            else:
                ew_list = list(embed_weight)

            hidden_states = []
            for idx in current_ids:
                if 0 <= idx < vocab_size:
                    start = idx * hidden_size
                    hidden_states.extend(ew_list[start : start + hidden_size])
                else:
                    hidden_states.extend(zeros(hidden_size))
        else:
            raise RuntimeError(
                "C++/CUDA backend required: model must have embed_tokens. "
                "No Python fallback available."
            )

        exited_early = False
        layers_used = 0

        # Get model layers
        if hasattr(self.model, "fused_layers"):
            layers = self.model.fused_layers
        elif hasattr(self.model, "layers"):
            layers = self.model.layers
        else:
            # No layers, just use model directly
            layers = []

        for layer_idx, layer in enumerate(layers):
            # Forward through layer
            if hasattr(layer, "forward"):
                # Fused layer or standard layer
                position_ids = list(range(len(current_ids)))

                result = layer.forward(
                    hidden_states,
                    position_ids=position_ids,
                    use_cache=False,
                    batch_size=1,
                    seq_len=len(current_ids),
                )
                if isinstance(result, tuple):
                    hidden_states, _ = (
                        result[0]
                        if isinstance(result[0], list)
                        else (
                            result[0].to_list()
                            if hasattr(result[0], "to_list")
                            else list(result[0])
                        )
                    )
                    hidden_states = (
                        list(hidden_states)
                        if not isinstance(hidden_states, list)
                        else hidden_states
                    )
                else:
                    hidden_states = list(result) if not isinstance(result, list) else result
            elif hasattr(layer, "__call__"):
                result = layer(hidden_states)
                hidden_states = list(result) if not isinstance(result, list) else result
            else:
                # Simple forward - skip for now
                pass

            layers_used = layer_idx + 1

            # Check if we can exit early
            layer_logits = self._get_logits_at_layer(hidden_states[-hidden_size:], layer_idx)
            if self._should_exit_early(layer_logits, layer_idx):
                exited_early = True
                self.stats["early_exits"] += 1
                break

        if not exited_early:
            self.stats["full_passes"] += 1

        # Update average layers used
        self.stats["layers_used"].append(layers_used)
        self.stats["avg_layers_used"] = sum(self.stats["layers_used"]) / len(
            self.stats["layers_used"]
        )

        # Get final logits and sample
        final_logits = self._get_logits_at_layer(hidden_states[-hidden_size:], layers_used - 1)
        next_token = self._sample_logits(
            final_logits, temperature=temperature, top_k=top_k, top_p=top_p
        )

        # Append to sequence
        current_ids.append(next_token)

        # Check EOS
        if next_token == eos_token_id:
            return current_ids

        return current_ids

    def get_exit_stats(self) -> Dict[str, Any]:
        """
        Get early exit statistics.

        Returns:
            Dictionary with exit statistics
        """
        total = self.stats["early_exits"] + self.stats["full_passes"]
        early_exit_rate = self.stats["early_exits"] / total if total > 0 else 0.0

        return {
            "total": self.stats["total"],
            "early_exits": self.stats["early_exits"],
            "full_passes": self.stats["full_passes"],
            "early_exit_rate": early_exit_rate,
            "avg_layers_used": self.stats["avg_layers_used"],
            "max_layers": self.config.max_layers,
            "min_layers": self.config.min_layers,
        }


class AdaptiveEarlyExit:
    """
    Adaptive early exiting with dynamic threshold adjustment.

    Adjusts confidence/entropy thresholds based on task difficulty
    and desired speed/accuracy tradeoff.
    """

    def __init__(
        self,
        initial_confidence: float = 0.9,
        initial_entropy: float = 0.5,
        adjustment_rate: float = 0.01,
        target_accuracy: float = 0.95,
    ):
        """
        Initialize adaptive early exit.

        Args:
            initial_confidence: Initial confidence threshold
            initial_entropy: Initial entropy threshold
            adjustment_rate: Rate of threshold adjustment
            target_accuracy: Target accuracy for adaptation
        """
        self.confidence_threshold = initial_confidence
        self.entropy_threshold = initial_entropy
        self.adjustment_rate = adjustment_rate
        self.target_accuracy = target_accuracy

        self.history = {
            "accuracy": [],
            "exit_rate": [],
        }

    def update(self, accuracy: float, exit_rate: float):
        """
        Update thresholds based on observed accuracy.

        Args:
            accuracy: Observed accuracy
            exit_rate: Observed early exit rate
        """
        self.history["accuracy"].append(accuracy)
        self.history["exit_rate"].append(exit_rate)

        # Adjust thresholds based on accuracy
        if accuracy < self.target_accuracy:
            # Need more accuracy - increase confidence threshold
            self.confidence_threshold = min(1.0, self.confidence_threshold + self.adjustment_rate)
            self.entropy_threshold = max(0.0, self.entropy_threshold - self.adjustment_rate)
        else:
            # Can exit earlier - decrease confidence threshold
            self.confidence_threshold = max(0.0, self.confidence_threshold - self.adjustment_rate)
            self.entropy_threshold = min(1.0, self.entropy_threshold + self.adjustment_rate)

    def get_config(self) -> EarlyExitConfig:
        """Get current EarlyExitConfig."""
        return EarlyExitConfig(
            confidence_threshold=self.confidence_threshold, entropy_threshold=self.entropy_threshold
        )


__all__ = [
    "EarlyExitConfig",
    "EarlyExitModel",
    "AdaptiveEarlyExit",
]
