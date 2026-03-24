"""
Heterogeneous Auto-Configuration Module.

Provides automatic GPU/CPU split calculation based on available hardware resources.

Features:
- Auto-detect VRAM and RAM availability
- Calculate optimal layer split for given model
- Support manual override via configuration
- Detailed logging of split configuration

Usage:
    >>> from inference_pio.plugins.common.heterogeneous_autoconfig import (
    ...     calculate_auto_split,
    ...     get_heterogeneous_config,
    ...     HeterogeneousConfig
    ... )
    >>>
    >>> # Auto-calculate split for Qwen3-VL-2B (28 layers)
    >>> config = calculate_auto_split(total_layers=28)
    >>> print(f"GPU: {config.gpu_layers}, CPU: {config.cpu_layers}")
    >>>
    >>> # Manual override
    >>> config = get_heterogeneous_config(
    ...     total_layers=28,
    ...     manual_gpu_layers=13,
    ...     manual_cpu_layers=15
    ... )
"""

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from inference_pio.plugins.common.hardware_config_wrapper import (
    get_cuda_memory_mb,
    get_recommended_cpu_threads,
    is_cuda_available,
)

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Add console handler if not present
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "[%(levelname)s] %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)


# Constants for Qwen3-VL-2B
DEFAULT_TOTAL_LAYERS = 28
LAYER_MEMORY_MB_FP16 = 140  # Approximate memory per layer in FP16 (MB)
VRAM_SAFETY_MARGIN = 0.8  # Use only 80% of VRAM for weights (reserve 20% for activations)
MIN_GPU_LAYERS = 4  # Minimum layers to justify GPU usage
MIN_CPU_LAYERS = 4  # Minimum layers for CPU fallback


@dataclass
class HeterogeneousConfig:
    """
    Heterogeneous execution configuration.

    Attributes:
        total_layers: Total number of model layers
        gpu_layers: Number of layers on GPU
        cpu_layers: Number of layers on CPU
        gpu_memory_mb: Available GPU VRAM in MB
        cpu_threads: Number of CPU threads to use
        auto_calculated: Whether config was auto-calculated or manually set
        split_reason: Reason for the split decision
    """

    total_layers: int
    gpu_layers: int
    cpu_layers: int
    gpu_memory_mb: int = 0
    cpu_threads: int = 4
    auto_calculated: bool = True
    split_reason: str = ""

    def __post_init__(self):
        """Validate configuration."""
        if self.gpu_layers + self.cpu_layers != self.total_layers:
            raise ValueError(
                f"gpu_layers ({self.gpu_layers}) + cpu_layers ({self.cpu_layers}) "
                f"must equal total_layers ({self.total_layers})"
            )
        if self.gpu_layers < 0 or self.cpu_layers < 0:
            raise ValueError("gpu_layers and cpu_layers must be non-negative")

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "total_layers": self.total_layers,
            "gpu_layers": self.gpu_layers,
            "cpu_layers": self.cpu_layers,
            "gpu_memory_mb": self.gpu_memory_mb,
            "cpu_threads": self.cpu_threads,
            "auto_calculated": self.auto_calculated,
            "split_reason": self.split_reason,
        }

    def __str__(self) -> str:
        """String representation."""
        return (
            f"HeterogeneousConfig(total={self.total_layers}, "
            f"GPU={self.gpu_layers}, CPU={self.cpu_layers}, "
            f"VRAM={self.gpu_memory_mb}MB, threads={self.cpu_threads})"
        )


def calculate_layers_for_vram(
    vram_mb: int,
    layer_memory_mb: float = LAYER_MEMORY_MB_FP16,
    safety_margin: float = VRAM_SAFETY_MARGIN,
    total_layers: int = DEFAULT_TOTAL_LAYERS,
) -> int:
    """
    Calculate how many layers fit in available VRAM.

    Args:
        vram_mb: Available VRAM in MB
        layer_memory_mb: Memory per layer in MB (default: 140MB for Qwen3-VL-2B FP16)
        safety_margin: Safety margin factor (default: 0.8 = use 80% of VRAM)
        total_layers: Total model layers (upper bound)

    Returns:
        Number of layers that fit in VRAM
    """
    usable_vram = vram_mb * safety_margin
    layers_fit = int(usable_vram / layer_memory_mb)

    # Clamp to valid range
    layers_fit = max(0, min(layers_fit, total_layers))

    return layers_fit


def calculate_auto_split(
    total_layers: int = DEFAULT_TOTAL_LAYERS,
    layer_memory_mb: float = LAYER_MEMORY_MB_FP16,
    safety_margin: float = VRAM_SAFETY_MARGIN,
    min_gpu_layers: int = MIN_GPU_LAYERS,
    min_cpu_layers: int = MIN_CPU_LAYERS,
    verbose: bool = True,
) -> HeterogeneousConfig:
    """
    Calculate automatic GPU/CPU split based on available hardware.

    Algorithm:
    1. Detect if CUDA is available
    2. Get available VRAM
    3. Calculate how many layers fit in VRAM (with safety margin)
    4. Assign remaining layers to CPU
    5. Ensure minimum layer constraints are met

    Args:
        total_layers: Total number of model layers
        layer_memory_mb: Memory per layer in MB
        safety_margin: VRAM safety margin (0.0-1.0)
        min_gpu_layers: Minimum GPU layers to justify usage
        min_cpu_layers: Minimum CPU layers for fallback
        verbose: Whether to log detailed information

    Returns:
        HeterogeneousConfig with calculated split
    """
    # Detect hardware
    cuda_available = is_cuda_available()
    vram_mb = get_cuda_memory_mb() if cuda_available else 0
    cpu_threads = get_recommended_cpu_threads()

    split_reason = ""
    gpu_layers = 0
    cpu_layers = total_layers

    if not cuda_available:
        # No CUDA - CPU only
        split_reason = "CUDA not available - CPU only mode"
        gpu_layers = 0
        cpu_layers = total_layers
        logger.warning("CUDA not detected - using CPU-only mode")
    elif vram_mb == 0:
        # CUDA available but no VRAM detected
        split_reason = "No VRAM detected - CPU only mode"
        gpu_layers = 0
        cpu_layers = total_layers
        logger.warning("CUDA available but no VRAM detected - using CPU-only mode")
    else:
        # Calculate layers that fit in VRAM
        gpu_layers = calculate_layers_for_vram(
            vram_mb=vram_mb,
            layer_memory_mb=layer_memory_mb,
            safety_margin=safety_margin,
            total_layers=total_layers,
        )

        # Apply minimum constraints
        if gpu_layers > 0 and gpu_layers < min_gpu_layers:
            # Too few GPU layers - might as well use CPU only
            # But keep minimum GPU layers if some VRAM is available
            if vram_mb >= layer_memory_mb * min_gpu_layers * safety_margin:
                gpu_layers = min_gpu_layers
                split_reason = f"Minimum GPU layers enforced ({min_gpu_layers})"
            else:
                gpu_layers = 0
                split_reason = "Insufficient VRAM for minimum GPU layers"
        elif gpu_layers > total_layers - min_cpu_layers:
            # Too many GPU layers - leave minimum for CPU
            gpu_layers = total_layers - min_cpu_layers
            split_reason = f"CPU minimum layers reserved ({min_cpu_layers})"
        else:
            split_reason = "Auto-calculated based on VRAM"

        cpu_layers = total_layers - gpu_layers

        if verbose:
            logger.info(f"CUDA detected: {vram_mb} MB VRAM available")
            logger.info(f"Layer memory: ~{layer_memory_mb} MB (FP16)")
            logger.info(f"Safety margin: {safety_margin * 100:.0f}%")

    config = HeterogeneousConfig(
        total_layers=total_layers,
        gpu_layers=gpu_layers,
        cpu_layers=cpu_layers,
        gpu_memory_mb=vram_mb,
        cpu_threads=cpu_threads,
        auto_calculated=True,
        split_reason=split_reason,
    )

    if verbose:
        logger.info("=" * 60)
        logger.info("HETEROGENEOUS AUTO-CONFIGURATION")
        logger.info("=" * 60)
        logger.info(f"Total layers: {total_layers}")
        logger.info(f"GPU layers: {gpu_layers} ({gpu_layers / total_layers * 100:.1f}%)")
        logger.info(f"CPU layers: {cpu_layers} ({cpu_layers / total_layers * 100:.1f}%)")
        logger.info(f"GPU memory: {vram_mb} MB")
        logger.info(f"CPU threads: {cpu_threads}")
        logger.info(f"Split reason: {split_reason}")
        logger.info("=" * 60)

    return config


def get_heterogeneous_config(
    total_layers: int = DEFAULT_TOTAL_LAYERS,
    manual_gpu_layers: Optional[int] = None,
    manual_cpu_layers: Optional[int] = None,
    layer_memory_mb: float = LAYER_MEMORY_MB_FP16,
    safety_margin: float = VRAM_SAFETY_MARGIN,
    verbose: bool = True,
) -> HeterogeneousConfig:
    """
    Get heterogeneous configuration (auto or manual).

    If manual values are provided, they take precedence over auto-calculation.
    This allows users to override the automatic split.

    Args:
        total_layers: Total number of model layers
        manual_gpu_layers: Manual GPU layers override (None = auto)
        manual_cpu_layers: Manual CPU layers override (None = auto)
        layer_memory_mb: Memory per layer in MB (for auto mode)
        safety_margin: VRAM safety margin (for auto mode)
        verbose: Whether to log detailed information

    Returns:
        HeterogeneousConfig with final split

    Raises:
        ValueError: If manual values are invalid
    """
    # Check if manual override is requested
    if manual_gpu_layers is not None or manual_cpu_layers is not None:
        # Validate manual values
        if manual_gpu_layers is not None and manual_cpu_layers is not None:
            # Both provided - validate sum
            if manual_gpu_layers + manual_cpu_layers != total_layers:
                raise ValueError(
                    f"manual_gpu_layers ({manual_gpu_layers}) + "
                    f"manual_cpu_layers ({manual_cpu_layers}) must equal "
                    f"total_layers ({total_layers})"
                )
            gpu_layers = manual_gpu_layers
            cpu_layers = manual_cpu_layers
            split_reason = "Manual override"
        elif manual_gpu_layers is not None:
            # Only GPU provided - calculate CPU
            if manual_gpu_layers < 0 or manual_gpu_layers > total_layers:
                raise ValueError(
                    f"manual_gpu_layers ({manual_gpu_layers}) must be between "
                    f"0 and total_layers ({total_layers})"
                )
            gpu_layers = manual_gpu_layers
            cpu_layers = total_layers - manual_gpu_layers
            split_reason = f"Manual GPU override ({gpu_layers} layers)"
        else:
            # Only CPU provided - calculate GPU
            if manual_cpu_layers < 0 or manual_cpu_layers > total_layers:
                raise ValueError(
                    f"manual_cpu_layers ({manual_cpu_layers}) must be between "
                    f"0 and total_layers ({total_layers})"
                )
            cpu_layers = manual_cpu_layers
            gpu_layers = total_layers - manual_cpu_layers
            split_reason = f"Manual CPU override ({cpu_layers} layers)"

        # Get hardware info for logging
        vram_mb = get_cuda_memory_mb() if is_cuda_available() else 0
        cpu_threads = get_recommended_cpu_threads()

        config = HeterogeneousConfig(
            total_layers=total_layers,
            gpu_layers=gpu_layers,
            cpu_layers=cpu_layers,
            gpu_memory_mb=vram_mb,
            cpu_threads=cpu_threads,
            auto_calculated=False,
            split_reason=split_reason,
        )

        if verbose:
            logger.info("=" * 60)
            logger.info("HETEROGENEOUS CONFIGURATION (MANUAL OVERRIDE)")
            logger.info("=" * 60)
            logger.info(f"Total layers: {total_layers}")
            logger.info(f"GPU layers: {gpu_layers} (MANUAL)")
            logger.info(f"CPU layers: {cpu_layers} (MANUAL)")
            logger.info(f"Split reason: {split_reason}")
            logger.info("=" * 60)

        return config
    else:
        # Auto-calculate
        return calculate_auto_split(
            total_layers=total_layers,
            layer_memory_mb=layer_memory_mb,
            safety_margin=safety_margin,
            verbose=verbose,
        )


def validate_split_config(
    gpu_layers: int,
    cpu_layers: int,
    total_layers: int,
    vram_mb: Optional[int] = None,
    layer_memory_mb: float = LAYER_MEMORY_MB_FP16,
    safety_margin: float = VRAM_SAFETY_MARGIN,
) -> Tuple[bool, str]:
    """
    Validate a split configuration.

    Checks:
    - Sum equals total layers
    - Non-negative values
    - GPU layers fit in VRAM (if VRAM provided)

    Args:
        gpu_layers: Proposed GPU layers
        cpu_layers: Proposed CPU layers
        total_layers: Total model layers
        vram_mb: Available VRAM (optional, skip VRAM check if None)
        layer_memory_mb: Memory per layer in MB
        safety_margin: VRAM safety margin

    Returns:
        Tuple of (is_valid, error_message)
        error_message is empty if valid
    """
    # Check sum
    if gpu_layers + cpu_layers != total_layers:
        return False, (
            f"gpu_layers ({gpu_layers}) + cpu_layers ({cpu_layers}) = {gpu_layers + cpu_layers}, "
            f"expected {total_layers}"
        )

    # Check non-negative
    if gpu_layers < 0:
        return False, f"gpu_layers ({gpu_layers}) cannot be negative"
    if cpu_layers < 0:
        return False, f"cpu_layers ({cpu_layers}) cannot be negative"

    # Check VRAM constraint
    if vram_mb is not None and gpu_layers > 0:
        required_vram = gpu_layers * layer_memory_mb / safety_margin
        if required_vram > vram_mb:
            return False, (
                f"GPU layers ({gpu_layers}) require ~{required_vram:.0f} MB VRAM, "
                f"but only {vram_mb} MB available"
            )

    return True, ""


def setup_heterogeneous_pipeline_auto(
    total_layers: int = DEFAULT_TOTAL_LAYERS,
    manual_gpu_layers: Optional[int] = None,
    manual_cpu_layers: Optional[int] = None,
    verbose: bool = True,
) -> Tuple[HeterogeneousConfig, bool]:
    """
    Setup heterogeneous pipeline with automatic configuration.

    Combines auto-configuration with pipeline setup.

    Args:
        total_layers: Total number of model layers
        manual_gpu_layers: Manual GPU layers override (None = auto)
        manual_cpu_layers: Manual CPU layers override (None = auto)
        verbose: Whether to log detailed information

    Returns:
        Tuple of (HeterogeneousConfig, setup_successful)
        setup_successful is False if C++ backend unavailable
    """
    from inference_pio.plugins.common.pipeline_heterogeneous_wrapper import (
        get_pipeline_heterogeneous,
    )

    # Get configuration
    config = get_heterogeneous_config(
        total_layers=total_layers,
        manual_gpu_layers=manual_gpu_layers,
        manual_cpu_layers=manual_cpu_layers,
        verbose=verbose,
    )

    # Try to setup pipeline
    pipeline = get_pipeline_heterogeneous()

    if not pipeline.available:
        logger.warning(
            "Pipeline Heterogeneous C++ backend not available. "
            "Falling back to CPU-only execution."
        )
        return config, False

    try:
        # Use mid_layer = gpu_layers (CPU gets layers gpu_layers to total_layers)
        mid_layer = config.gpu_layers

        pipeline.setup(
            total_layers=total_layers,
            mid_layer=mid_layer,
            cuda_device_id=0,
            opencl_device_id=0,
            transfer_buffer_size=0,
        )

        if not pipeline.is_ready():
            logger.error("Failed to initialize heterogeneous pipeline")
            return config, False

        logger.info(
            f"Heterogeneous pipeline setup complete: {config.gpu_layers} GPU + {config.cpu_layers} CPU"
        )
        return config, True

    except Exception as e:
        logger.error(f"Failed to setup heterogeneous pipeline: {e}")
        return config, False


def print_heterogeneous_config(config: HeterogeneousConfig):
    """
    Print configuration in a formatted way.

    Args:
        config: HeterogeneousConfig to print
    """
    print("\n" + "=" * 70)
    print("HETEROGENEOUS EXECUTION CONFIGURATION")
    print("=" * 70)
    print(f"  Total Layers:     {config.total_layers}")
    print(
        f"  GPU Layers:       {config.gpu_layers} ({config.gpu_layers / config.total_layers * 100:.1f}%)"
    )
    print(
        f"  CPU Layers:       {config.cpu_layers} ({config.cpu_layers / config.total_layers * 100:.1f}%)"
    )
    print(f"  GPU Memory:       {config.gpu_memory_mb} MB")
    print(f"  CPU Threads:      {config.cpu_threads}")
    print(f"  Auto-Calculated:  {'Yes' if config.auto_calculated else 'No (Manual)'}")
    print(f"  Split Reason:     {config.split_reason}")
    print("=" * 70)

    # Memory estimate
    estimated_gpu_memory = config.gpu_layers * LAYER_MEMORY_MB_FP16
    print("\nMEMORY ESTIMATES:")
    print(
        f"  GPU Memory Usage: ~{estimated_gpu_memory} MB ({estimated_gpu_memory / config.gpu_memory_mb * 100:.1f}% of VRAM)"
        if config.gpu_memory_mb > 0
        else "  GPU Memory Usage: N/A"
    )
    print(f"  Layer Memory:     ~{LAYER_MEMORY_MB_FP16} MB per layer (FP16)")
    print("=" * 70 + "\n")


__all__ = [
    "HeterogeneousConfig",
    "calculate_auto_split",
    "get_heterogeneous_config",
    "validate_split_config",
    "setup_heterogeneous_pipeline_auto",
    "print_heterogeneous_config",
    # Constants
    "DEFAULT_TOTAL_LAYERS",
    "LAYER_MEMORY_MB_FP16",
    "VRAM_SAFETY_MARGIN",
    "MIN_GPU_LAYERS",
    "MIN_CPU_LAYERS",
]
