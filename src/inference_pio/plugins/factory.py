"""
Plugin Factory for Automatic Processor Plugin Selection

This module provides the factory logic to automatically select and
instantiate the most appropriate hardware processor plugin based on
the system profile.
"""

import logging
from typing import Optional

from .base.hardware_analyzer import (
    SystemProfile,
    get_system_profile,
)
from .amd.amd_ryzen_plugin import create_amd_ryzen_plugin
from .base.plugin_interface import HardwareProcessorPluginInterface
from .cpu.plugin import create_generic_cpu_plugin
from .intel.intel_comet_lake_plugin import create_intel_comet_lake_plugin
from .intel.intel_kaby_lake_plugin import create_intel_kaby_lake_plugin

logger = logging.getLogger(__name__)


def get_processor_plugin(
    profile: Optional[SystemProfile] = None,
) -> HardwareProcessorPluginInterface:
    """
    Automatically selects and instantiates the best processor plugin.

    Args:
        profile: Optional SystemProfile. If not provided, it will be analyzed
                 automatically.

    Returns:
        An instance of a class implementing HardwareProcessorPluginInterface.
    """
    if profile is None:
        profile = get_system_profile()

    cpu_brand = profile.cpu_brand
    logger.info(f"Auto-detecting processor plugin for CPU: {cpu_brand}")

    # Normalize for case-insensitive matching
    cpu_brand_lower = cpu_brand.lower()

    # Intel Kaby Lake (i5-7500)
    is_kaby_lake = "i5-7500" in cpu_brand or (
        "kaby lake" in cpu_brand_lower and "i5" in cpu_brand_lower
    )
