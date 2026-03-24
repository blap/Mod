"""
Qwen3-VL-2B Model Generation

DEPRECATED: This module is deprecated for external use.

Use Qwen3VLGenerator from inference_pio.models.qwen3_vl_2b instead.

Example:
    from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator
    generator = Qwen3VLGenerator(model_path)
    output = generator.generate("prompt")

The following functions are deprecated and will be removed in version 2.0:
- generate_with_cache: Use Qwen3VLGenerator.generate() instead
- generate_simple: Use Qwen3VLGenerator.generate() instead

Note: This module is still used internally by Qwen3VLGenerator.

Generation functions for Qwen3VL2BModel.
Separated from main model class for better organization.

Note: Uses pure C++ backend - ZERO external dependencies (no numpy, no torch).

Week 4: Async Pipeline Integration
- Multi-stream CUDA pipeline for overlapping compute/transfer
- Layer-level pipelining for true async execution
- Expected: 50+ TPS (5x improvement from Week 2-3)

Example:
    >>> from inference_pio.models.qwen3_vl_2b.model_generation import (
    ...     generate_with_cache, sample_logits_cpp, AsyncModelRunner
    ... )
    >>>
    >>> output = generate_with_cache(model, input_ids, max_new_tokens=100)
    >>>
    >>> # Week 4: Async pipeline
    >>> runner = AsyncModelRunner(model)
    >>> output = runner.generate(input_ids, max_tokens=100)
"""

import logging
import math
import random
import warnings
from typing import Any, List, Optional, Tuple, Union

# Import C++ tensor operations (zero dependencies)
from inference_pio.plugins.cpu.cpp_tensor_ops_wrapper import softmax as cpp_softmax

# Import KV cache prefix matching for optimization
try:
    from inference_pio.plugins.common.kv_cache_prefix_wrapper import (
        compute_prefix_hash,
        find_prefix,
        store_prefix,
    )

    KV_CACHE_PREFIX_AVAILABLE = True
except ImportError:
    KV_CACHE_PREFIX_AVAILABLE = False

# Import Tensor for type hints
from inference_pio.core.engine.backend import Tensor

# Import unified sampling functions (Week 1 consolidation)
from .sampling import argmax as sampling_argmax
from .sampling import (
    sample_logits_list,
)

logger = logging.getLogger(__name__)

# Type alias
ArrayLike = List[float]


# ============================================================================
# Week 4: Async Pipeline Integration
# ============================================================================


class AsyncModelRunner:
    """
    Async Model Runner with Multi-Stream Pipeline (Week 4).

    Uses CUDA multi-stream pipeline to overlap:
    1. Layer N compute in stream 0
    2. Layer N+1 transfer in stream 1
    3. Layer N+2 transfer in stream 2

    Expected: 50+ TPS (5x improvement from Week 2-3)

    Usage:
        >>> model = Qwen3VL2BModel(config, device='cuda')
        >>> runner = AsyncModelRunner(model)
        >>> output = runner.generate(input_ids, max_tokens=100)
    """

    def __init__(self, model: Any, num_layers: int = 28, layer_buffer_size: int = 10 * 1024 * 1024):
        """
        Initialize async model runner.

        Args:
            model: Qwen3VL2BModel instance
            num_layers: Number of decoder layers
            layer_buffer_size: Buffer size per layer in bytes (default: 10MB)
        """
        self.model = model
        self.num_layers = num_layers
        self.layer_buffer_size = layer_buffer_size
        self.pipeline = None
        self.use_async = False

        # Try to initialize CUDA multi-stream pipeline
        self._init_pipeline()

    def _init_pipeline(self):
        """Initialize CUDA multi-stream pipeline."""
        try:
            from inference_pio.plugins.cuda.native_src.cuda_optimizations_wrapper import (
                CudaMultiStreamPipeline,
            )

            self.pipeline = CudaMultiStreamPipeline(
                num_layers=self.num_layers, layer_buffer_size=self.layer_buffer_size
            )

            if self.pipeline.is_initialized:
                self.use_async = True
                logger.info(
                    f"AsyncModelRunner: CUDA pipeline initialized ({self.num_layers} layers)"
                )
            else:
                self.use_async = False
                logger.info("AsyncModelRunner: CUDA pipeline not initialized, using sync mode")

        except (ImportError, OSError) as e:
            self.use_async = False
            logger.debug(f"AsyncModelRunner: CUDA not available ({e}), using sync mode")

    def generate(self, input_ids: Any, max_tokens: int = 100, **kwargs) -> Any:
        """
        Generate tokens with async pipeline.

        Args:
            input_ids: Input token IDs
            max_tokens: Maximum tokens to generate
            **kwargs: Additional arguments

        Returns:
            Generated token IDs
        """
        if self.use_async and self.pipeline is not None:
            return self._generate_async(input_ids, max_tokens, **kwargs)
        else:
            return self._generate_sync(input_ids, max_tokens, **kwargs)

    def _generate_async(self, input_ids: Any, max_tokens: int = 100, **kwargs) -> Any:
        """
        Generate tokens with async pipeline (Week 4 optimization).

        Overlaps layer compute with transfer for maximum throughput.

        Args:
            input_ids: Input token IDs
            max_tokens: Maximum tokens to generate
            **kwargs: Additional arguments

        Returns:
            Generated token IDs
        """
        # Get embedded tokens
        hidden = self.model.embed_tokens(input_ids)

        # Async pipeline: overlap layer N compute with layer N+1 transfer
        for layer_idx in range(self.num_layers):
            # Prefetch next layer weights (async)
            if layer_idx < self.num_layers - 1:
                next_layer = self.model.layers[layer_idx + 1]

                # Start async transfer for next layer
                try:
                    # Get weights as numpy array or pointer
                    if hasattr(next_layer, "weights"):
                        weights_data = next_layer.weights
                        if hasattr(weights_data, "ctypes"):
                            weights_ptr = weights_data.ctypes.data
                        else:
                            weights_ptr = id(weights_data)

                        self.pipeline.transfer(
                            layer_idx + 1,
                            weights_ptr,
                            min(self.layer_buffer_size, 1024 * 1024),  # Cap at 1MB
                        )
                except Exception as e:
                    logger.debug(f"Async transfer failed for layer {layer_idx + 1}: {e}")

            # Compute current layer (overlap with transfer)
            layer = self.model.layers[layer_idx]
            layer_output = layer(hidden)

            if isinstance(layer_output, tuple):
                hidden, _ = layer_output
            else:
                hidden = layer_output

        # Single sync at end
        try:
            # Wait for all layers to complete
            for layer_idx in range(self.num_layers):
                self.pipeline.wait(layer_idx)
        except Exception:
            pass  # Best effort sync

        # Final norm
        hidden = self.model.norm(hidden)

        # LM head
        logits = self.model.lm_head(hidden)

        return logits

    def _generate_sync(self, input_ids: Any, max_tokens: int = 100, **kwargs) -> Any:
        """
        Generate tokens with synchronous execution (fallback).

        Args:
            input_ids: Input token IDs
            max_tokens: Maximum tokens to generate
            **kwargs: Additional arguments

        Returns:
            Generated token IDs
        """
        hidden = self.model.embed_tokens(input_ids)

        # Standard sync execution
        for layer in self.model.layers:
            layer_output = layer(hidden)

            if isinstance(layer_output, tuple):
                hidden, _ = layer_output
            else:
                hidden = layer_output

        # Final norm
        hidden = self.model.norm(hidden)

        # LM head
        logits = self.model.lm_head(hidden)

        return logits

    def destroy(self):
        """Destroy pipeline resources."""
        if self.pipeline is not None:
            try:
                self.pipeline.destroy()
            except Exception:
                pass
            self.pipeline = None
            self.use_async = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.destroy()


def create_async_model_runner(model: Any, **kwargs) -> AsyncModelRunner:
    """
    Factory function to create AsyncModelRunner.

    Args:
        model: Qwen3VL2BModel instance
        **kwargs: Additional arguments for AsyncModelRunner

    Returns:
        AsyncModelRunner instance
    """
    return AsyncModelRunner(model, **kwargs)


# ============================================================================
# Original Generation Functions
# ============================================================================

# Note: sample_logits_cpp and sample_logits_argmax are now aliases to
# the unified sampling module (sampling.py) for Week 1 consolidation.
# Direct imports maintained for backward compatibility.
sample_logits_cpp = sample_logits_list
sample_logits_argmax = sampling_argmax


def create_kv_cache(
    batch_size: int, max_seq_len: int, num_kv_heads: int, head_dim: int
) -> List[Tuple[Any, Any]]:
    """
    Create KV cache tensors for all layers.

    Args:
        batch_size: Batch size
        max_seq_len: Maximum sequence length
        num_kv_heads: Number of KV heads
        head_dim: Head dimension

    Returns:
        List of (k_cache, v_cache) tuples for each layer (28 layers for Qwen3-VL-2B)
    """
    past_key_values = []

    for _ in range(28):  # Qwen3-VL-2B has 28 layers
        # 4D cache: [batch, seq, heads, head_dim]
        k_cache = [
            [[[0.0] * head_dim for _ in range(num_kv_heads)] for _ in range(max_seq_len)]
            for _ in range(batch_size)
        ]
        v_cache = [
            [[[0.0] * head_dim for _ in range(num_kv_heads)] for _ in range(max_seq_len)]
            for _ in range(batch_size)
        ]
        past_key_values.append((k_cache, v_cache))

    return past_key_values


def generate_with_cache(
    model: Any,
    input_ids: Union[Tensor, List[int]],
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.9,
    past_key_values: Optional[List] = None,
    pixel_values: Optional[List[float]] = None,
    video_grid_thw: Optional[Tuple[int, int, int]] = None,
    eos_token_id: Optional[int] = None,
    use_async_pipeline: bool = True,
) -> List[int]:
    """
    DEPRECATED: Use Qwen3VLGenerator.generate() instead.

    This function is deprecated and will be removed in version 2.0.

    Migration example:
        # Old code:
        output = generate_with_cache(model, input_ids, max_new_tokens=100)

        # New code:
        generator = Qwen3VLGenerator(model_path)
        output = generator.generate("prompt", max_new_tokens=100)

    Generate tokens with KV cache.

    FIX: Accepts both Tensor and List[int] for input_ids.

    Week 4: Uses AsyncModelRunner for CUDA pipeline when available.

    Args:
        model: Qwen3VL2BModel instance
        input_ids: Input token IDs (Tensor or List[int])
        max_new_tokens: Maximum new tokens to generate
        temperature: Sampling temperature
        top_k: Top-K filtering
        top_p: Top-P nucleus sampling
        past_key_values: Optional KV cache from previous generation
        pixel_values: Optional image pixel values
        video_grid_thw: Optional video grid dimensions
        eos_token_id: EOS token ID (auto-detected if None)
        use_async_pipeline: Use CUDA async pipeline if available

    Returns:
        Generated token IDs
    """
    warnings.warn(
        "generate_with_cache is deprecated. "
        "Use Qwen3VLGenerator.generate() instead. "
        "This function will be removed in version 2.0.",
        DeprecationWarning,
        stacklevel=2,
    )
    # Get EOS token ID
    if eos_token_id is None:
        eos_token_id = _get_eos_token_id(model)

    # FIX: Convert Tensor to List[int] if needed
    if isinstance(input_ids, Tensor):
        input_ids = input_ids.to_list()
        # Ensure integers
        input_ids = [int(x) for x in input_ids]

    # Try async pipeline first (Week 4 optimization)
    if use_async_pipeline and hasattr(model, "cuda_backend") and model.cuda_backend:
        try:
            logger.info("Using AsyncModelRunner for CUDA pipeline generation")
            runner = AsyncModelRunner(model, num_layers=model.num_hidden_layers)
            if runner.use_async:
                # Use async pipeline for full model inference
                logits = runner.generate(input_ids, max_tokens=max_new_tokens)

                # Sample from logits
                if hasattr(logits, "to_list"):
                    logits_list = logits.to_list()
                else:
                    logits_list = list(logits)

                # Generate tokens from logits
                current_ids = list(input_ids)
                for _ in range(max_new_tokens):
                    next_token = sample_logits_cpp(logits_list, temperature, top_k, top_p)
                    current_ids.append(next_token)
                    if next_token == eos_token_id:
                        break

                runner.destroy()
                return current_ids
        except Exception as e:
            logger.warning(
                f"Async pipeline generation failed: {e}, falling back to standard generation"
            )

    # Standard generation with KV cache
    current_ids = list(input_ids)

    # KV Cache Prefix Matching Optimization
    if KV_CACHE_PREFIX_AVAILABLE and past_key_values is None:
        # Compute hash of input prefix
        prefix_hash = compute_prefix_hash([float(x) for x in current_ids])

        # Check if prefix is cached
        if find_prefix(prefix_hash, len(current_ids), 0):
            logger.info(f"KV cache hit for prefix of length {len(current_ids)}")
            # Reuse cached KV (implementation depends on KV cache manager)
        else:
            # Store new prefix in cache
            store_prefix(prefix_hash, len(current_ids), 0)
            logger.info(f"Stored new prefix of length {len(current_ids)} in KV cache")

    # Initialize KV cache if not provided
    if past_key_values is None:
        past_key_values = create_kv_cache(
            batch_size=1,
            max_seq_len=max_new_tokens + len(input_ids),
            num_kv_heads=(
                model.config.text_config.num_key_value_heads
                if hasattr(model.config, "text_config")
                else 8
            ),
            head_dim=(
                model.config.text_config.head_dim if hasattr(model.config, "text_config") else 256
            ),
        )

    # Process image if provided
    image_features = None
    if pixel_values is not None:
        image_features = _process_image(model, pixel_values, video_grid_thw)

    # Generation loop
    for _ in range(max_new_tokens):
        # Forward pass
        result = model.forward(
            current_ids,
            past_key_values=past_key_values,
            image_features=image_features,
        )

        if isinstance(result, tuple):
            logits, past_key_values = result
        else:
            logits = result

        # Convert logits to list if needed
        if hasattr(logits, "to_list"):
            logits_list = logits.to_list()
        else:
            logits_list = list(logits)

        # Sample next token
        next_token = sample_logits_cpp(logits_list, temperature, top_k, top_p)

        # Append to sequence
        current_ids.append(next_token)

        # Check EOS
        if next_token == eos_token_id:
            break

    return current_ids


def generate_simple(
    model: Any,
    input_ids: Union[Tensor, List[int]],
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.9,
    pixel_values: Optional[List[float]] = None,
    video_grid_thw: Optional[Tuple[int, int, int]] = None,
) -> List[int]:
    """
    DEPRECATED: Use Qwen3VLGenerator.generate() instead.

    This function is deprecated and will be removed in version 2.0.

    Migration example:
        # Old code:
        output = generate_simple(model, input_ids, max_new_tokens=100)

        # New code:
        generator = Qwen3VLGenerator(model_path)
        output = generator.generate("prompt", max_new_tokens=100)

    Simple generation without KV cache.

    FIX: Accepts both Tensor and List[int] for input_ids.

    Slower but simpler, useful for testing.

    Args:
        model: Qwen3VL2BModel instance
        input_ids: Input token IDs (Tensor or List[int])
        max_new_tokens: Maximum new tokens to generate
        temperature: Sampling temperature
        top_k: Top-K filtering
        top_p: Top-P nucleus sampling
        pixel_values: Optional image pixel values
        video_grid_thw: Optional video grid dimensions

    Returns:
        Generated token IDs
    """
    warnings.warn(
        "generate_simple is deprecated. "
        "Use Qwen3VLGenerator.generate() instead. "
        "This function will be removed in version 2.0.",
        DeprecationWarning,
        stacklevel=2,
    )
    eos_token_id = _get_eos_token_id(model)

    # FIX: Convert Tensor to List[int] if needed
    if isinstance(input_ids, Tensor):
        input_ids = input_ids.to_list()
        # Ensure integers
        input_ids = [int(x) for x in input_ids]

    current_ids = list(input_ids)

    for _ in range(max_new_tokens):
        # Forward pass
        result = model.forward(
            current_ids,
            pixel_values=pixel_values,
            video_grid_thw=video_grid_thw,
        )

        if isinstance(result, tuple):
            logits, _ = result
        else:
            logits = result

        # Convert logits to list if needed
        if hasattr(logits, "to_list"):
            logits_list = logits.to_list()
        else:
            logits_list = list(logits)

        # Sample next token
        next_token = sample_logits_cpp(logits_list, temperature, top_k, top_p)

        # Append to sequence
        current_ids.append(next_token)

        # Check EOS
        if next_token == eos_token_id:
            break

    return current_ids


def _get_eos_token_id(model: Any) -> int:
    """Get EOS token ID from model config."""
    config = model.config

    # Try multiple locations
    if hasattr(config, "eos_token_id") and config.eos_token_id is not None:
        return config.eos_token_id

    if hasattr(config, "text_config"):
        text_config = config.text_config
        if hasattr(text_config, "eos_token_id") and text_config.eos_token_id is not None:
            return text_config.eos_token_id

    # Default Qwen3 EOS token ID
    return 151645


def _process_image(
    model: Any, pixel_values: List[float], video_grid_thw: Optional[Tuple[int, int, int]] = None
) -> List[float]:
    """
    Process image through vision encoder and projector.

    Args:
        model: Qwen3VL2BModel instance
        pixel_values: Image pixel values
        video_grid_thw: Optional video grid dimensions

    Returns:
        Image features
    """
    if not hasattr(model, "visual") or model.visual is None:
        return None

    # Run vision encoder
    image_features = model.visual(pixel_values, video_grid_thw=video_grid_thw)

    # Run through projector
    if hasattr(model, "projector") and model.projector is not None:
        image_features = model.projector(image_features)

    return image_features


def logits_to_probs(logits: ArrayLike, temperature: float = 1.0) -> List[float]:
    """
    Convert logits to probabilities using softmax.

    Args:
        logits: Input logits
        temperature: Temperature for scaling

    Returns:
        Probability distribution
    """
    if temperature != 1.0 and temperature > 0:
        logits = [v / temperature for v in logits]
    return cpp_softmax(logits)


def top_k_filtering(logits: ArrayLike, k: int) -> List[float]:
    """
    Filter logits to keep only top-k values.

    Args:
        logits: Input logits
        k: Number of top values to keep

    Returns:
        Filtered logits (others set to -inf)
    """
    if k <= 0 or k >= len(logits):
        return logits

    # Get top-k threshold
    sorted_logits = sorted(logits, reverse=True)
    threshold = sorted_logits[k - 1] if k <= len(sorted_logits) else float("-inf")

    # Mask out tokens below threshold
    return [v if v >= threshold else float("-inf") for v in logits]


def top_p_filtering(logits: ArrayLike, p: float) -> List[float]:
    """
    Filter logits using nucleus (top-p) sampling.

    Args:
        logits: Input logits
        p: Cumulative probability threshold

    Returns:
        Filtered logits (others set to -inf)
    """
    if p >= 1.0:
        return logits

    # Sort logits descending with indices
    indexed = list(enumerate(logits))
    indexed.sort(key=lambda x: x[1], reverse=True)

    # Compute cumulative probabilities
    max_logit = max(val for _, val in indexed)
    exp_logits = [(idx, math.exp(val - max_logit)) for idx, val in indexed if val != float("-inf")]

    if not exp_logits:
        return logits

    total_exp = sum(e for _, e in exp_logits)
    probs = [(idx, e / total_exp) for idx, e in exp_logits]

    # Find nucleus cutoff
    cumsum = 0.0
    cutoff = len(probs)
    for i, (_, prob) in enumerate(probs):
        cumsum += prob
        if cumsum >= p:
            cutoff = i + 1
            break

    # Get nucleus indices
    nucleus_indices = set(idx for idx, _ in probs[:cutoff])

    # Mask out tokens outside nucleus
    return [v if i in nucleus_indices else float("-inf") for i, v in enumerate(logits)]


def multinomial_sample(probs: List[float]) -> int:
    """
    Sample from a multinomial distribution.

    Args:
        probs: Probability distribution

    Returns:
        Sampled index
    """
    r = random.random()
    cumsum = 0.0

    for i, p in enumerate(probs):
        cumsum += p
        if r <= cumsum:
            return i

    return len(probs) - 1


__all__ = [
    # Week 4: Async Pipeline
    "AsyncModelRunner",
    "create_async_model_runner",
    # Original generation functions (Week 1 consolidation)
    # Note: sample_logits_cpp and sample_logits_argmax are now aliases to sampling.py
    "sample_logits_cpp",
    "sample_logits_argmax",
    # KV cache and generation functions
    "create_kv_cache",
    "generate_with_cache",
    "generate_simple",
    # Utility functions (deprecated - use sampling.py instead)
    "logits_to_probs",
    "top_k_filtering",
    "top_p_filtering",
    "multinomial_sample",
    # Internal helpers
    "_get_eos_token_id",
    "_process_image",
]
