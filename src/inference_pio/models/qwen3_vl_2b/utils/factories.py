"""
Factory functions for Qwen3-VL-2B components.

Consolidated factory pattern to avoid duplication and provide
a clean API for creating model components.

Example:
    >>> from inference_pio.models.qwen3_vl_2b.utils.factories import (
    ...     create_config, create_model, create_vision_encoder
    ... )
    >>>
    >>> config = create_config(hidden_size=2048, num_hidden_layers=28)
    >>> model = create_model(config, device='cpu')
    >>> vision_encoder = create_vision_encoder(config, device='cpu')
"""

from typing import TYPE_CHECKING, Any, List, Optional


from ..config import (
    Qwen3VL2BConfig,
)

if TYPE_CHECKING:
    from ..model import Qwen3VL2BModel

from ..architecture import (
    Qwen3VLDecoderLayer,
    Qwen3VLGQAAttention,
    Qwen3VLSwiGLUMLP,
)
from ..multimodal_projector.merger import (
    DeepStackManager,
    VisionLanguageMerger,
)
from ..vision_encoder import SigLIP2VisionEncoder


def create_config(
    hidden_size: int = 2048,
    num_hidden_layers: int = 28,
    num_attention_heads: int = 16,
    num_key_value_heads: int = 8,
    intermediate_size: int = 6144,
    vocab_size: int = 151936,
    rms_norm_eps: float = 1e-6,
    rope_theta: float = 5000000,
    tie_word_embeddings: bool = False,
    deepstack_layers: List[int] = None,
    gpu_layers: Optional[int] = None,
    **kwargs: Any,
) -> Qwen3VL2BConfig:
    """
    Create Qwen3VL2BConfig with specified parameters.

    Args:
        hidden_size: Hidden size (default: 2048)
        num_hidden_layers: Number of hidden layers (default: 28)
        num_attention_heads: Number of attention heads (default: 16)
        num_key_value_heads: Number of KV heads for GQA (default: 8)
        intermediate_size: MLP intermediate size (default: 6144)
        vocab_size: Vocabulary size (default: 151936)
        rms_norm_eps: RMSNorm epsilon (default: 1e-6)
        rope_theta: RoPE theta (default: 5000000)
        tie_word_embeddings: Tie input/output embeddings (default: False)
        deepstack_layers: Layers for DeepStack injection (default: [0, 1, 2])
        gpu_layers: Number of layers on GPU (default: None = auto)
        **kwargs: Additional config parameters

    Returns:
        Qwen3VL2BConfig instance

    Example:
        >>> config = create_config(
        ...     hidden_size=2048,
        ...     num_hidden_layers=28,
        ...     num_attention_heads=16
        ... )
    """
    config = Qwen3VL2BConfig()

    # Set text config
    config.text_config.hidden_size = hidden_size
    config.text_config.num_hidden_layers = num_hidden_layers
    config.text_config.num_attention_heads = num_attention_heads
    config.text_config.num_key_value_heads = num_key_value_heads
    config.text_config.intermediate_size = intermediate_size
    config.text_config.vocab_size = vocab_size
    config.text_config.rms_norm_eps = rms_norm_eps
    config.text_config.rope_theta = rope_theta

    # Set other config
    config.tie_word_embeddings = tie_word_embeddings
    config.deepstack_layers = deepstack_layers if deepstack_layers is not None else [0, 1, 2]
    config.gpu_layers = gpu_layers

    # Apply kwargs
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)
        elif hasattr(config.text_config, key):
            setattr(config.text_config, key, value)

    return config


def create_vision_encoder(config: Qwen3VL2BConfig, device: str = "cpu") -> SigLIP2VisionEncoder:
    """
    Create SigLIP2VisionEncoder.

    Args:
        config: Model config
        device: Device to run on ('cpu', 'cuda', 'opencl')

    Returns:
        SigLIP2VisionEncoder instance

    Example:
        >>> config = create_config()
        >>> vision_encoder = create_vision_encoder(config, device='cpu')
    """
    return SigLIP2VisionEncoder(config, device=device)


def create_merger(config: Qwen3VL2BConfig, device: str = "cpu") -> VisionLanguageMerger:
    """
    Create VisionLanguageMerger.

    Args:
        config: Model config
        device: Device to run on

    Returns:
        VisionLanguageMerger instance
    """
    return VisionLanguageMerger(config, device=device)


def create_deepstack_manager(config: Qwen3VL2BConfig, device: str = "cpu") -> DeepStackManager:
    """
    Create DeepStackManager.

    Args:
        config: Model config
        device: Device to run on

    Returns:
        DeepStackManager instance
    """
    return DeepStackManager(config, device=device)


def create_decoder_layer(
    config: Qwen3VL2BConfig, layer_idx: int = 0, device: str = "cpu"
) -> Qwen3VLDecoderLayer:
    """
    Create Qwen3VLDecoderLayer.

    Args:
        config: Model config
        layer_idx: Layer index (default: 0)
        device: Device to run on

    Returns:
        Qwen3VLDecoderLayer instance

    Example:
        >>> config = create_config()
        >>> layer = create_decoder_layer(config, layer_idx=0, device='cpu')
    """
    return Qwen3VLDecoderLayer(config, layer_idx=layer_idx, device=device)


def create_attention(
    config: Qwen3VL2BConfig, layer_idx: int = 0, device: str = "cpu"
) -> Qwen3VLGQAAttention:
    """
    Create Qwen3VLGQAAttention.

    Args:
        config: Model config
        layer_idx: Layer index
        device: Device to run on

    Returns:
        Qwen3VLGQAAttention instance
    """
    return Qwen3VLGQAAttention(config, layer_idx=layer_idx, device=device)


def create_mlp(
    config: Qwen3VL2BConfig, layer_idx: int = 0, device: str = "cpu"
) -> Qwen3VLSwiGLUMLP:
    """
    Create Qwen3VLSwiGLUMLP.

    Args:
        config: Model config
        layer_idx: Layer index
        device: Device to run on

    Returns:
        Qwen3VLSwiGLUMLP instance
    """
    return Qwen3VLSwiGLUMLP(config, layer_idx=layer_idx, device=device)


def create_model(
    config: Qwen3VL2BConfig = None,
    device: str = "cpu",
    gpu_layers: Optional[int] = None,
    skip_weight_init: bool = False,
    skip_vision: bool = False,
    **kwargs: Any,
) -> "Qwen3VL2BModel":
    """
    Create Qwen3VL2BModel.

    Args:
        config: Model config (auto-created if None)
        device: Device to run on
        gpu_layers: Number of layers on GPU (None = auto-calculateste)
        skip_weight_init: Skip weight initialization
        skip_vision: Skip vision encoder (text-only mode)
        **kwargs: Additional model parameters

    Returns:
        Qwen3VL2BModel instance

    Example:
        >>> model = create_model(device='cpu')
        >>> model = create_model(
        ...     hidden_size=2048,
        ...     num_hidden_layers=28,
        ...     device='cuda:0'
        ... )
    """
    # Lazy import to avoid circular dependency
    from ..model import Qwen3VL2BModel

    if config is None:
        config = create_config(**kwargs)

    # Pass gpu_layers to config if provided
    if gpu_layers is not None:
        config.gpu_layers = gpu_layers

    return Qwen3VL2BModel(
        config, device=device, skip_weight_init=skip_weight_init, skip_vision=skip_vision, **kwargs
    )


def create_text_only_model(
    hidden_size: int = 2048,
    num_hidden_layers: int = 28,
    num_attention_heads: int = 16,
    num_key_value_heads: int = 8,
    intermediate_size: int = 6144,
    vocab_size: int = 151936,
    device: str = "cpu",
    **kwargs: Any,
) -> "Qwen3VL2BModel":
    """
    Create text-only Qwen3VL2BModel (without vision encoder).

    Useful for testing or when vision is not needed.

    Args:
        hidden_size: Hidden size
        num_hidden_layers: Number of hidden layers
        num_attention_heads: Number of attention heads
        num_key_value_heads: Number of KV heads
        intermediate_size: MLP intermediate size
        vocab_size: Vocabulary size
        device: Device to run on
        **kwargs: Additional parameters

    Returns:
        Qwen3VL2BModel instance (text-only)
    """
    # Lazy import to avoid circular dependency
    from ..model import Qwen3VL2BModel

    config = create_config(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        intermediate_size=intermediate_size,
        vocab_size=vocab_size,
        **kwargs,
    )

    return Qwen3VL2BModel(config, device=device, skip_vision=True)


__all__ = [
    # Config factory
    "create_config",
    # Component factories
    "create_vision_encoder",
    "create_merger",
    "create_deepstack_manager",
    "create_decoder_layer",
    "create_attention",
    "create_mlp",
    # Model factories
    "create_model",
    "create_text_only_model",
]
