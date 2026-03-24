"""
=============================================================================
ENGINE MODULE - BACKWARD COMPATIBILITY INIT
=============================================================================

Módulo de inicialização do engine com compatibilidade retroativa.
Este arquivo mantém os imports antigos funcionando enquanto migra
para a nova estrutura modular.

Autor: Inference PIO Team
Data: 2026-02-27
=============================================================================
"""

from .cuda_context import (
    CudaContext,
    CudaContextManager,
    cuda_context,
    destroy_all_contexts,
    get_cuda_context,
    get_device_count,
)
from .cuda_streams import (
    CudaStream,
    CudaStreamManager,
    create_stream,
    cuda_stream,
    destroy_all_streams,
    get_default_stream,
    get_stream,
    stream_context,
)

# Import all modules for backward compatibility
from .tensor_pool import TensorPool, pool_disabled, pool_stats_context

# Re-export from backend.py for backward compatibility
# These imports ensure that existing code continues to work
try:
    from .backend import (  # Other exports from backend.py
        HAS_CUDA,
        HAS_CPU,
        Backend,
        CUDAAvailable,
        Tensor,
        Module,
        Linear,
        Embedding,
        RMSNorm,
        ModuleList,
        GELU,
        SiLU,
        cuda_free,
        cuda_malloc,
        cuda_memcpy_d2h,
        cuda_memcpy_h2d,
        tensor_ops,
        initialize,
    )

    BACKEND_AVAILABLE = True
except ImportError:
    BACKEND_AVAILABLE = False
    # Define stubs for backward compatibility
    Tensor = None
    Module = None
    Linear = None
    Embedding = None
    RMSNorm = None
    ModuleList = None
    GELU = None
    SiLU = None
    Backend = None
    CUDAAvailable = None
    HAS_CUDA = False

    def cuda_malloc(*args, **kwargs):
        raise RuntimeError("CUDA backend not available")

    def cuda_free(*args, **kwargs):
        pass

    def cuda_memcpy_h2d(*args, **kwargs):
        raise RuntimeError("CUDA backend not available")

    def cuda_memcpy_d2h(*args, **kwargs):
        raise RuntimeError("CUDA backend not available")

    tensor_ops = None

# Define __all__ for explicit exports
__all__ = [
    # Tensor Pool
    "TensorPool",
    "pool_disabled",
    "pool_stats_context",
    # CUDA Context
    "CudaContext",
    "CudaContextManager",
    "get_cuda_context",
    "get_device_count",
    "destroy_all_contexts",
    "cuda_context",
    # CUDA Streams
    "CudaStream",
    "CudaStreamManager",
    "create_stream",
    "get_stream",
    "get_default_stream",
    "destroy_all_streams",
    "cuda_stream",
    "stream_context",
    # Backend (backward compatibility)
    "Tensor",
    "Module",
    "Linear",
    "Embedding",
    "RMSNorm",
    "ModuleList",
    "GELU",
    "SiLU",
    "Backend",
    "CUDAAvailable",
    "HAS_CUDA",
    "cuda_malloc",
    "cuda_free",
    "cuda_memcpy_h2d",
    "cuda_memcpy_d2h",
    "tensor_ops",
    "initialize",
    "BACKEND_AVAILABLE",
]

# Module metadata
__version__ = "1.0.0"
__author__ = "Inference PIO Team"

# Log module initialization
try:
    from ...utils.logging_utils import log_info

    log_info("Engine", "Engine module initialized with backward compatibility")
except ImportError:
    pass
