"""
Model Loader Package

Provides ultra-fast weight loading for all models.

Primary exports:
- UltraFastWeightLoader: Main ultra-fast loader (recommended)
- load_weights_ultra_fast: Convenience function

Legacy exports (for backward compatibility):
- GenericFastWeightLoader: Previous generation loader
- ModelLoader: Legacy alias for GenericFastWeightLoader
"""

# Legacy: Previous generation loader (backward compatibility)
from .fast_weight_loader import AsyncPrefetcher as LegacyAsyncPrefetcher
from .fast_weight_loader import (
    GenericFastWeightLoader,
)
from .fast_weight_loader import SafetensorsMmapReader as LegacySafetensorsMmapReader
from .fast_weight_loader import WeightsCache as LegacyWeightsCache
from .fast_weight_loader import (
    load_weights_fast,
)

# Primary: Ultra-fast loader (recommended for all new code)
from .ultra_fast_loader import (
    CacheStats,
    DirectSafetensorsReader,
    GenericKeyMapper,
    MultiLevelCache,
    ParallelTensorLoader,
    TensorInfo,
    UltraFastWeightLoader,
    load_weights_ultra_fast,
)

# ============================================================================
# Backward Compatibility Aliases
# ============================================================================
# ModelLoader was renamed to GenericFastWeightLoader in refactoring
# Keep alias for backward compatibility with model_factory.py and other code

ModelLoader = GenericFastWeightLoader

__all__ = [
    # PRIMARY: Ultra-fast loader (recommended)
    "UltraFastWeightLoader",
    "DirectSafetensorsReader",
    "MultiLevelCache",
    "ParallelTensorLoader",
    "GenericKeyMapper",
    "load_weights_ultra_fast",
    "TensorInfo",
    "CacheStats",
    # LEGACY: Previous generation (backward compatibility only)
    "GenericFastWeightLoader",
    "LegacyWeightsCache",
    "LegacySafetensorsMmapReader",
    "LegacyAsyncPrefetcher",
    "load_weights_fast",
    # Backward compatibility alias
    "ModelLoader",
]
