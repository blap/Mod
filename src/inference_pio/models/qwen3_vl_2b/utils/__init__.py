"""
Qwen3-VL-2B Utils Module

Provides tensor utilities, weight loading, and helper functions.

Example:
    >>> from inference_pio.models.qwen3_vl_2b.utils import (
    ...     tensor_normalize, safe_getattr, GenericFastWeightLoader,
    ...     HardwareDetector, HardwareInfo, HardwareConfig, DLLManager,
    ...     GPUBackend, GPUBackendConfig
    ... )
"""

# Weight loading utilities
from inference_pio.core.model_loader import (
    GenericFastWeightLoader,
)
from inference_pio.core.model_loader import LegacySafetensorsMmapReader as SafetensorsMmapReader
from inference_pio.core.model_loader import LegacyWeightsCache as WeightsCache
from inference_pio.core.model_loader import (
    load_weights_fast,
)

# DLL management
from .dll_manager import (
    DLLManager,
    create_dll_manager,
    validate_dlls,
)

# Factory functions
from .factories import (
    create_attention,
    create_config,
    create_decoder_layer,
    create_deepstack_manager,
    create_merger,
    create_mlp,
    create_model,
    create_text_only_model,
    create_vision_encoder,
)

# GPU Backend
from .gpu_backend import (
    GPUBackend,
    GPUBackendConfig,
)

# Hardware detection
from .hardware_detector import (
    HardwareConfig,
    HardwareDetector,
    HardwareInfo,
)

# Mixins for code consolidation
from .mixins import (
    ClearMixin,
    StatsResetMixin,
)

# Tensor utilities
from .tensor_utils import (
    batch_tensor_operation,
    gelu,
    safe_getattr,
    safe_hasattr,
    silu,
    softmax,
    tensor_abs,
    tensor_clip,
    tensor_concat,
    tensor_max,
    tensor_mean,
    tensor_min,
    tensor_negate,
    tensor_normalize,
    tensor_operation,
    tensor_scale,
    tensor_shift,
    tensor_std,
    tensor_sum,
    tensor_to_dtype,
)

# Aliases for backward compatibility (deprecated - use direct imports)
# FastWeightsLoader is deprecated - use GenericFastWeightLoader directly
FastWeightsLoader = GenericFastWeightLoader
load_qwen3_vl_weights_fast = load_weights_fast

__all__ = [
    # Hardware detection
    "HardwareDetector",
    "HardwareInfo",
    "HardwareConfig",
    # DLL management
    "DLLManager",
    "create_dll_manager",
    "validate_dlls",
    # GPU Backend
    "GPUBackend",
    "GPUBackendConfig",
    # Mixins
    "StatsResetMixin",
    "ClearMixin",
    # Tensor operations
    "tensor_operation",
    "tensor_normalize",
    "tensor_clip",
    "tensor_scale",
    "tensor_shift",
    "tensor_abs",
    "tensor_negate",
    "tensor_concat",
    "tensor_sum",
    "tensor_mean",
    "tensor_min",
    "tensor_max",
    "tensor_std",
    "tensor_to_dtype",
    "batch_tensor_operation",
    # Activations
    "softmax",
    "silu",
    "gelu",
    # Safe attribute access
    "safe_getattr",
    "safe_hasattr",
    # Factory functions
    "create_config",
    "create_model",
    "create_vision_encoder",
    "create_merger",
    "create_deepstack_manager",
    "create_decoder_layer",
    "create_attention",
    "create_mlp",
    "create_text_only_model",
    # Weight loading
    "GenericFastWeightLoader",
    "FastWeightsLoader",  # Deprecated
    "load_weights_fast",
    "load_qwen3_vl_weights_fast",  # Deprecated alias
    # Components
    "WeightsCache",
    "SafetensorsMmapReader",
]
