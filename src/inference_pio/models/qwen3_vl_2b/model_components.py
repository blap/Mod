"""
Qwen3-VL-2B Model Components

Component creation functions for Qwen3VL2BModel.
Separated from main model class for better organization.

Example:
    >>> from inference_pio.models.qwen3_vl_2b.model_components import (
    ...     create_embed_tokens, create_layers, create_norm, create_lm_head
    ... )
    >>>
    >>> config = Qwen3VL2BConfig()
    >>> embed_tokens = create_embed_tokens(config, device='cpu')
    >>> layers = create_layers(config, device='cpu')
"""

import logging
from typing import Any, List, Optional, Tuple

from inference_pio.core.engine.backend import Embedding, RMSNorm

from .architecture import Qwen3VLDecoderLayer
from .config import Qwen3VL2BConfig

logger = logging.getLogger(__name__)


def create_embed_tokens(
    config: Qwen3VL2BConfig, device: str = "cpu", skip_init: bool = True
) -> Embedding:
    """
    Create token embedding layer.

    Args:
        config: Model config
        device: Device to run on
        skip_init: If True, skip weight initialization (faster)

    Returns:
        Embedding layer
    """
    vocab_size = config.text_config.vocab_size
    hidden_size = config.text_config.hidden_size

    logger.debug(f"Creating embed_tokens: vocab={vocab_size}, hidden={hidden_size}")
    return Embedding(vocab_size, hidden_size)


def create_layers(
    config: Qwen3VL2BConfig,
    device: str = "cpu",
    gpu_layers: Optional[int] = None,
    skip_init: bool = True,
) -> List[Qwen3VLDecoderLayer]:
    """
    Create decoder layers with CPU/GPU distribution.

    Args:
        config: Model config
        device: Default device (used if gpu_layers is None)
        gpu_layers: Number of layers on GPU (None = auto-calculate)
        skip_init: If True, skip weight initialization (faster)

    Returns:
        List of decoder layers
    """
    num_hidden_layers = config.text_config.num_hidden_layers

    # Auto-calculate GPU layers if not specified
    if gpu_layers is None:
        gpu_layers = _calculate_optimal_gpu_layers(config)

    # Clamp to valid range
    gpu_layers = min(max(0, gpu_layers), num_hidden_layers)

    logger.info(f"Creating {num_hidden_layers} decoder layers: {gpu_layers} on GPU")

    layers = []
    for i in range(num_hidden_layers):
        # Determine device for this layer
        layer_device = "cuda:0" if i < gpu_layers else "cpu"
        layer = Qwen3VLDecoderLayer(config, layer_idx=i, device=layer_device, skip_init=skip_init)
        layers.append(layer)

    return layers


def create_norm(config: Qwen3VL2BConfig, device: str = "cpu", skip_init: bool = True) -> RMSNorm:
    """
    Create final RMSNorm layer.

    Args:
        config: Model config
        device: Device to run on
        skip_init: If True, skip weight initialization (faster)

    Returns:
        RMSNorm layer
    """
    hidden_size = config.text_config.hidden_size
    rms_norm_eps = config.text_config.rms_norm_eps

    return RMSNorm(hidden_size, eps=rms_norm_eps)


def create_lm_head(
    config: Qwen3VL2BConfig,
    device: str = "cpu",
    embed_tokens: Optional[Embedding] = None,
    skip_init: bool = True,
) -> Optional[Any]:
    """
    Create LM head (or use tied embeddings).

    If tie_word_embeddings is True, returns None (uses embed_tokens weight).
    Otherwise, creates a separate Linear layer.

    Args:
        config: Model config
        device: Device to run on
        embed_tokens: Optional embedding layer for tied weights
        skip_init: If True, skip weight initialization (faster)

    Returns:
        LM head layer or None if tied
    """
    if config.tie_word_embeddings:
        logger.debug("Using tied word_embeddings (no separate lm_head)")
        return None

    # Create separate Linear layer if not tied
    logger.debug("Creating separate lm_head")
    from inference_pio.core.engine.backend import Linear

    vocab_size = config.text_config.vocab_size
    hidden_size = config.text_config.hidden_size
    lm_head = Linear(hidden_size, vocab_size)
    return lm_head


def _calculate_optimal_gpu_layers(config: Qwen3VL2BConfig) -> int:
    """
    Calculateste optimal number of layers to keep on GPU.

    Uses heuristics based on model size and typical VRAM.

    Args:
        config: Model config

    Returns:
        Recommended number of GPU layers
    """
    # Default: keep all layers on CPU for safety
    # Can be overridden by config.gpu_layers
    if hasattr(config, "gpu_layers") and config.gpu_layers is not None:
        return config.gpu_layers

    # GPU layer allocation heuristic:
    # - 2GB VRAM can hold approximately 4 layers for 2B model
    # - Future enhancement: query GPU memory via pynvml/cudaMemGetInfo
    # - For now, default to CPU-only for maximum compatibility
    return 0  # Default to CPU-only


def create_vision_components(
    config: Qwen3VL2BConfig, device: str = "cpu", skip_vision: bool = False
) -> Tuple[Optional[Any], Optional[Any]]:
    """
    Create vision encoder and projector components.

    Args:
        config: Model config with use_patch_merge option
        device: Device to run on
        skip_vision: If True, return (None, None)

    Returns:
        Tuple of (vision_encoder, projector) or (None, None)
    """
    if skip_vision:
        logger.info("Skipping vision encoder (text-only mode)")
        return None, None

    from .multimodal_projector.merger import Qwen3VLMultimodalProjector
    from .vision_encoder import SigLIP2VisionEncoder

    # Check if patch merge is enabled
    use_patch_merge = getattr(config, "use_patch_merge", False)
    if use_patch_merge:
        logger.info("Creating vision encoder with patch merge optimization (256 -> 64 patches)")
    else:
        logger.info("Creating vision encoder (standard mode, 256 patches)")

    visual = SigLIP2VisionEncoder(config, device=device, use_patch_merge=use_patch_merge)
    projector = Qwen3VLMultimodalProjector(config, device=device)

    return visual, projector


def create_deepstack_manager(config: Qwen3VL2BConfig, device: str = "cpu") -> Any:
    """
    Create DeepStack manager for multi-level feature injection.

    Args:
        config: Model config
        device: Device to run on

    Returns:
        DeepStackManager instance
    """
    from .multimodal_projector.merger import DeepStackManager

    return DeepStackManager(config, device=device)


__all__ = [
    "create_embed_tokens",
    "create_layers",
    "create_norm",
    "create_lm_head",
    "create_vision_components",
    "create_deepstack_manager",
    "_calculate_optimal_gpu_layers",
]
