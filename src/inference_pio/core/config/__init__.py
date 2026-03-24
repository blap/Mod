"""
Core Config Package

Hardware configuration and model configuration utilities.
"""

from .hardware import HardwareConfig, get_hardware_config
from .model_config import ModelConfig

__all__ = [
    "HardwareConfig",
    "get_hardware_config",
    "ModelConfig",
]
