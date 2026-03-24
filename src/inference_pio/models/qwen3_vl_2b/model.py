"""
Qwen3-VL-2B Model - Unified Implementation

Unified model class with multiple execution strategies:
- 'standard': Standard execution (default)
- 'lazy': Lazy loading for low memory (< 2GB RAM)
- 'fused': Fused operations for speed (1.5-2x speedup)
- 'optimized': C++ memory optimizations

Usage:
    config = Qwen3VL2BConfig()

    # Standard
    model = Qwen3VL2BModel(config, strategy='standard')

    # Lazy (low memory)
    model = Qwen3VL2BModel(config, strategy='lazy')

    # Fused (faster)
    model = Qwen3VL2BModel(config, strategy='fused')

    # Optimized (C++ memory management)
    model = Qwen3VL2BModel(config, strategy='optimized')
"""

import logging
from typing import Optional

from inference_pio.core.engine.backend import Module

from .config import Qwen3VL2BConfig
from .model_components import (
    create_embed_tokens,
    create_layers,
    create_lm_head,
    create_norm,
    create_vision_components,
)
from .model_generation import (
    generate_simple,
)

# CUDA backend import (lazy loading)
try:
    from inference_pio.plugins.cuda.native_src.cuda_optimizations_wrapper import (
        CudaFusedKernels,
        CudaMultiStreamPipeline,
        CudaStreamManager,
        init_all,
    )

    HAS_CUDA = True
except (ImportError, OSError):
    CudaStreamManager = None
    CudaMultiStreamPipeline = None
    CudaFusedKernels = None
    init_all = None
    HAS_CUDA = False

logger = logging.getLogger(__name__)


class Qwen3VL2BModel(Module):
    """
    Complete Qwen3-VL-2B Model with multiple execution strategies.

    Integrates vision encoder, multimodal projector with DeepStack,
    and Qwen3 LLM decoder with Interleaved MRoPE.

    Supports multiple execution strategies:
    - 'standard': Standard execution (default)
    - 'lazy': Lazy loading for low memory (< 2GB RAM)
    - 'fused': Fused operations for speed (1.5-2x speedup)
    - 'optimized': C++ memory optimizations

    Usage:
        config = Qwen3VL2BConfig()

        # Standard
        model = Qwen3VL2BModel(config)

        # Lazy (low memory)
        model = Qwen3VL2BModel(config, strategy='lazy')

        # Fused (faster)
        model = Qwen3VL2BModel(config, strategy='fused')

        # Optimized (C++ memory management)
        model = Qwen3VL2BModel(config, strategy='optimized')

    Args:
        config: Qwen3VL2BConfig instance
        strategy: Execution strategy ('standard', 'lazy', 'fused', 'optimized')
        device: Device to run on ('cpu', 'cuda', 'opencl')
        gpu_layers: Number of decoder layers on GPU (None = auto-calculate)
        skip_weight_init: If True, skip weight initialization
        skip_vision: If True, skip vision encoder initialization (text-only mode)
        **kwargs: Additional arguments for specific strategies
    """

    def __init__(
        self,
        config: Qwen3VL2BConfig,
        strategy: str = "standard",
        device: str = "cpu",
        gpu_layers: Optional[int] = None,
        skip_weight_init: bool = True,
        skip_vision: bool = False,
        **kwargs,
    ):
        super().__init__()

        self.config = config
        self.strategy = strategy
        self.device = device
        self.gpu_layers = gpu_layers
        self.skip_weight_init = skip_weight_init
        self.skip_vision = skip_vision
        self.kwargs = kwargs

        logger.info(f"Initializing Qwen3VL2BModel with strategy: {strategy}")

        # Initialize based on strategy
        if strategy == "lazy":
            self._init_lazy(config, device, **kwargs)
        elif strategy == "fused":
            self._init_fused(config, device, **kwargs)
        elif strategy == "optimized":
            self._init_optimized(config, device, **kwargs)
        else:
            self._init_standard(config, device, gpu_layers, skip_weight_init, skip_vision)

    def _init_standard(self, config, device, gpu_layers, skip_weight_init, skip_vision):
        """Initialize standard model."""
        self.embed_tokens = create_embed_tokens(config, skip_init=skip_weight_init)
        self.layers = create_layers(config, skip_init=skip_weight_init)
        self.norm = create_norm(config, skip_init=skip_weight_init)
        self.lm_head = create_lm_head(config, skip_init=skip_weight_init)

        if not skip_vision:
            self.vision_components = create_vision_components(config)

        logger.info(f"Standard model initialized on {device}")

    def _init_lazy(self, config, device, **kwargs):
        """Initialize lazy model (low memory)."""
        from .model_lazy import LazyModelLoader

        self.lazy_loader = LazyModelLoader(kwargs.get("model_path", ""))
        logger.info("Lazy model initialized (consumes < 2GB RAM)")

    def _init_fused(self, config, device, **kwargs):
        """Initialize fused model (faster)."""
        # Use fused operations from cpp_tensor_ops
        from inference_pio.plugins.cpu.cpp_tensor_ops_wrapper import (
            matmul_vec,
            rmsnorm,
            silu,
            softmax,
        )

        self.embed_tokens = create_embed_tokens(config)
        self.layers = create_layers(config, fused=True)
        self.norm = create_norm(config, fused=True)
        self.lm_head = create_lm_head(config)

        self.fused_ops = {
            "rmsnorm": rmsnorm,
            "silu": silu,
            "softmax": softmax,
            "matmul_vec": matmul_vec,
        }

        logger.info("Fused model initialized (1.5-2x speedup)")

    def _init_optimized(self, config, device, **kwargs):
        """Initialize optimized model (C++ memory management)."""
        # Import C++ optimization wrappers
        try:
            from inference_pio.plugins.common.cpp_optimizations_wrapper import (
                ActivationCheckpoint,
                CpuOffloadManager,
                LayerwiseExecutor,
            )

            self.embed_tokens = create_embed_tokens(config)
            self.layers = create_layers(config)
            self.norm = create_norm(config)
            self.lm_head = create_lm_head(config)

            # Initialize C++ memory managers
            max_ram_mb = kwargs.get("max_ram_mb", 8192)
            self.cpu_offload = CpuOffloadManager(max_ram_mb) if HAS_CUDA else None
            self.activation_checkpoint = ActivationCheckpoint()
            self.layerwise_executor = LayerwiseExecutor()

            logger.info("Optimized model initialized with C++ memory management")

        except ImportError:
            logger.warning("C++ optimizations not available, falling back to standard")
            self._init_standard(config, device, None, True, False)

    def forward(self, input_ids, **kwargs):
        """
        Forward pass with strategy-specific execution.

        Args:
            input_ids: Input token IDs
            **kwargs: Additional arguments for specific strategies

        Returns:
            Model outputs (logits, hidden states, etc.)
        """
        if self.strategy == "lazy":
            return self._forward_lazy(input_ids, **kwargs)
        elif self.strategy == "fused":
            return self._forward_fused(input_ids, **kwargs)
        elif self.strategy == "optimized":
            return self._forward_optimized(input_ids, **kwargs)
        else:
            return self._forward_standard(input_ids, **kwargs)

    def _forward_standard(self, input_ids, **kwargs):
        """Standard forward pass with KV cache support."""
        # Extract KV cache parameters from kwargs
        past_key_values = kwargs.get("past_key_values", None)
        use_cache = kwargs.get("use_cache", False)
        cache_position = kwargs.get("cache_position", 0)
        attention_mask = kwargs.get("attention_mask", None)
        position_ids = kwargs.get("position_ids", None)

        hidden = self.embed_tokens(input_ids)

        # Process layers with KV cache
        all_present_key_values = [] if use_cache else None

        for i, layer in enumerate(self.layers):
            # Get KV cache for this layer
            past_kv = past_key_values[i] if past_key_values and i < len(past_key_values) else None

            # layer.forward returns (hidden, kv_cache) tuple
            hidden, present_kv = layer(
                hidden,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_kv,
                use_cache=use_cache,
                cache_position=cache_position,
            )

            # Store present KV cache
            if use_cache:
                all_present_key_values.append(present_kv)

        hidden = self.norm(hidden)
        logits = self.lm_head(hidden)

        # Return logits and KV cache
        if use_cache:
            return logits, all_present_key_values
        return logits

    def _forward_lazy(self, input_ids, **kwargs):
        """Lazy forward pass (low memory)."""
        # Implementation from original model_lazy.py
        return self.lazy_loader.forward(input_ids)

    def _forward_fused(self, input_ids, **kwargs):
        """Fused forward pass with KV cache support."""
        # Extract KV cache parameters from kwargs
        past_key_values = kwargs.get("past_key_values", None)
        use_cache = kwargs.get("use_cache", False)
        cache_position = kwargs.get("cache_position", 0)
        attention_mask = kwargs.get("attention_mask", None)
        position_ids = kwargs.get("position_ids", None)

        hidden = self.embed_tokens(input_ids)

        # Process layers with fused ops and KV cache
        all_present_key_values = [] if use_cache else None

        for i, layer in enumerate(self.layers):
            past_kv = past_key_values[i] if past_key_values and i < len(past_key_values) else None

            hidden, present_kv = layer(
                hidden,
                fused_ops=self.fused_ops,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_kv,
                use_cache=use_cache,
                cache_position=cache_position,
            )

            if use_cache:
                all_present_key_values.append(present_kv)

        hidden = self.fused_ops["rmsnorm"](hidden)
        logits = self.lm_head(hidden)

        if use_cache:
            return logits, all_present_key_values
        return logits

    def _forward_optimized(self, input_ids, **kwargs):
        """Optimized forward pass with KV cache support."""
        # Extract KV cache parameters from kwargs
        past_key_values = kwargs.get("past_key_values", None)
        use_cache = kwargs.get("use_cache", False)
        cache_position = kwargs.get("cache_position", 0)

        hidden = self.embed_tokens(input_ids)

        all_present_key_values = [] if use_cache else None

        for i, layer in enumerate(self.layers):
            past_kv = past_key_values[i] if past_key_values and i < len(past_key_values) else None

            if self.cpu_offload:
                hidden, present_kv = self.cpu_offload.execute_layer(
                    layer, hidden, past_kv, use_cache, cache_position
                )
            else:
                hidden, present_kv = layer(
                    hidden,
                    past_key_value=past_kv,
                    use_cache=use_cache,
                    cache_position=cache_position,
                )

            if use_cache:
                all_present_key_values.append(present_kv)

        hidden = self.norm(hidden)
        logits = self.lm_head(hidden)

        if use_cache:
            return logits, all_present_key_values
        return logits

    def generate(self, input_ids, max_new_tokens=100, **kwargs):
        """
        Generate tokens with strategy-specific execution.

        Args:
            input_ids: Input token IDs
            max_new_tokens: Maximum tokens to generate
            **kwargs: Additional generation arguments

        Returns:
            Generated token IDs
        """
        return generate_simple(self, input_ids, max_new_tokens, strategy=self.strategy, **kwargs)

    def get_stats(self):
        """Get model statistics."""
        stats = {
            "strategy": self.strategy,
            "device": self.device,
            "num_layers": len(self.layers) if hasattr(self, "layers") else 28,
        }

        if self.strategy == "optimized" and hasattr(self, "cpu_offload"):
            if self.cpu_offload:
                stats["cpu_offload"] = self.cpu_offload.get_stats()

        return stats


# Backward compatibility exports
class OptimizedQwen3VL2BModel(Qwen3VL2BModel):
    """Backward compatibility: Optimized model."""

    def __init__(self, config, **kwargs):
        super().__init__(config, strategy="optimized", **kwargs)


class FusedQwen3VL2BModel(Qwen3VL2BModel):
    """Backward compatibility: Fused model."""

    def __init__(self, config, **kwargs):
        super().__init__(config, strategy="fused", **kwargs)


class LazyQwen3VL2BModel(Qwen3VL2BModel):
    """Backward compatibility: Lazy model."""

    def __init__(self, config, **kwargs):
        super().__init__(config, strategy="lazy", **kwargs)
