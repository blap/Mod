"""
Model utility functions for Qwen3-VL-2B tests.
"""

from typing import Any, Dict, Optional

from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel


def create_test_config(
    num_layers: int = 2,
    hidden_size: int = 256,
    vocab_size: int = 1000,
    **kwargs: Any,
) -> Qwen3VL2BConfig:
    """
    Create a small test configuration for fast testing.

    Args:
        num_layers: Number of hidden layers (default: 2)
        hidden_size: Hidden size (default: 256)
        vocab_size: Vocabulary size (default: 1000)
        **kwargs: Additional config parameters

    Returns:
        Qwen3VL2BConfig with small/fast settings
    """
    config = Qwen3VL2BConfig()
    config.text_config.num_hidden_layers = num_layers
    config.text_config.hidden_size = hidden_size
    config.text_config.vocab_size = vocab_size
    config.text_config.num_attention_heads = 4
    config.text_config.num_key_value_heads = 2
    config.text_config.intermediate_size = hidden_size * 2

    # Apply any additional kwargs
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)
        elif hasattr(config.text_config, key):
            setattr(config.text_config, key, value)

    return config


def create_test_model(
    config: Optional[Qwen3VL2BConfig] = None,
    device: str = "cpu",
    skip_weights: bool = True,
    **kwargs: Any,
) -> Qwen3VL2BModel:
    """
    Create a test model with small configuration.

    Args:
        config: Config to use (creates test config if None)
        device: Device to load model on
        skip_weights: Skip weight initialization for speed
        **kwargs: Additional config parameters

    Returns:
        Qwen3VL2BModel ready for testing
    """
    if config is None:
        config = create_test_config(**kwargs)

    model = Qwen3VL2BModel(
        config,
        device=device,
        skip_weight_init=skip_weights,
    )

    return model


def get_model_info(model: Qwen3VL2BModel) -> Dict[str, Any]:
    """
    Get model information for testing.

    Args:
        model: Model to get info from

    Returns:
        Dictionary with model information
    """
    return {
        "num_layers": model.num_hidden_layers,
        "hidden_size": model.hidden_size,
        "vocab_size": model.vocab_size,
        "device": model.device,
    }
