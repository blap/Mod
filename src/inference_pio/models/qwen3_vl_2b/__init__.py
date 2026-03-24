"""
Qwen3-VL-2B Model Package

Unified API for Qwen3-VL-2B inference with a single public interface.

Public API (RECOMMENDED):
    from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

    generator = Qwen3VLGenerator(
        model_path="path/to/model.safetensors"
    )
    response = generator.generate("Hello, how are you?", max_new_tokens=50)

Deprecated API (will be removed in version 2.0):
    from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

    # DEPRECATED: Use Qwen3VLGenerator instead
    pipeline = Qwen3VLInferencePipeline(...)

Features:
    - Zero external dependencies (no numpy, no torch)
    - Pure C++ backend for core operations
    - CUDA/OpenCL acceleration support
    - Async multimodal processing
    - KV caching for efficient generation
    - Flash Attention 2 support
    - Speculative decoding (2-3x speedup)
    - Continuous batching
    - GPU/CUDA auto-detection (NEW!)

Inference Modes:
    - 'standard': Full model in memory (~8GB, fastest)
    - 'lazy': Lazy loading with mmap (< 2GB, slower)
    - 'batched': Continuous batching for multiple requests
    - 'adaptive': Auto GPU/CPU decision based on resources

Note:
    Qwen3VLGenerator is the RECOMMENDED API for all use cases.
    Qwen3VLInferencePipeline is deprecated and will be removed in version 2.0.
    All other classes are internal implementation details.

GPU/CUDA Support (NEW):
    from inference_pio.models.qwen3_vl_2b import (
        print_gpu_status,
        configure_gpu_inference,
        is_cuda_available
    )

    # Check GPU status
    print_gpu_status()

    # Auto-configure for GPU inference
    config = configure_gpu_inference()
    print(f"Using backend: {config['backend']}")
"""


# Core backend components
from inference_pio.core.engine.backend import (
    GELU,
    Conv2d,
    Embedding,
    Linear,
    Module,
    RMSNorm,
    SiLU,
    Tensor,
)

# ModuleList precisa ser importado separadamente (não exportado em backend.py)
try:
    from inference_pio.core.engine.module import ModuleList
except ImportError:
    # Fallback se ModuleList não estiver disponível
    ModuleList = None

# Config
from .config import (
    Qwen3VL2BConfig,
    Qwen3VLMergerConfig,
    Qwen3VLTextConfig,
    Qwen3VLVisionConfig,
    create_qwen3_vl_2b_config,
)

# Constants
from .constants import (
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    NUM_ATTENTION_HEADS,
    NUM_HIDDEN_LAYERS,
    NUM_KEY_VALUE_HEADS,
    VOCAB_SIZE,
)

# Inference Pipeline (DEPRECATED - will be removed in version 2.0)
from .inference_pipeline import Qwen3VLInferencePipeline

# Inferencer (NEW API - v2.0+)
from .inferencer import Inferencer, InferencerConfig

# Model (unified implementation)
from .model import Qwen3VL2BModel

# Generator (UNIFIED SIMPLE API - RECOMMENDED)
# Generation Config
from .qwen3vl_generator import GenerationConfig, Qwen3VLGenerator

# Tokenizer
from .tokenizer import (
    SPECIAL_TOKENS,
    Qwen3VLTokenizer,
    get_tokenizer,
)

# GPU Detection and Configuration (NEW!)
try:
    from .gpu_detector import (
        BackendConfig,
        GPUDetector,
        GPUInfo,
        detect_gpu,
        get_gpu_detector,
        get_recommended_backend,
        is_cuda_available,
    )
    from .gpu_inference_integration import (
        auto_configure_device,
        can_use_gpu_for_inference,
        configure_gpu_inference,
        get_gpu_backend_config,
        get_gpu_memory_info,
        get_optimal_dll_path,
        load_cuda_dll,
        print_gpu_status,
        setup_cuda_dll_signatures,
    )

    GPU_SUPPORT_AVAILABLE = True
except ImportError:
    # GPU support not available - define stubs
    GPU_SUPPORT_AVAILABLE = False

    class GPUDetector:
        pass

    class GPUInfo:
        pass

    class BackendConfig:
        pass

    def get_gpu_detector():
        raise RuntimeError("GPU detector not available")

    def detect_gpu():
        return {"cuda_available": False}

    def get_recommended_backend():
        return "cpu"

    def is_cuda_available():
        return False

    def print_gpu_status():
        print("GPU support not available")

    def get_gpu_backend_config():
        return None

    def configure_gpu_inference(**kwargs):
        return {
            "device": "cpu",
            "device_id": -1,
            "dll_path": "",
            "vram_mb": 0,
            "compute_capability": None,
            "optimized": False,
            "backend": "cpu",
            "reason": "GPU support not available",
        }

    def load_cuda_dll(dll_path):
        return None

    def setup_cuda_dll_signatures(lib):
        pass

    def get_gpu_memory_info():
        return {"total_mb": 0, "available_mb": 0, "used_mb": 0}

    def can_use_gpu_for_inference(**kwargs):
        return False

    def auto_configure_device(device="auto"):
        return device if device != "auto" else "cpu"

    def get_optimal_dll_path():
        return ""


# Exports - ONLY PUBLIC API
__all__ = [
    # Unified API (RECOMMENDED)
    "Qwen3VLGenerator",  # API simples (RECOMMENDED)
    "Inferencer",  # NOVA API v2.0+ (RECOMMENDED)
    "InferencerConfig",  # Configuração do Inferencer
    # Deprecated APIs (will be removed in version 2.0)
    "Qwen3VLInferencePipeline",  # DEPRECATED: Use Qwen3VLGenerator instead
    # Internal classes (not part of public API)
    "Qwen3VL2BModel",
    "GenerationConfig",
    # Configs (necessary for advanced usage)
    "Qwen3VL2BConfig",
    "Qwen3VLVisionConfig",
    "Qwen3VLMergerConfig",
    "Qwen3VLTextConfig",
    "create_qwen3_vl_2b_config",
    # Constants
    "VOCAB_SIZE",
    "HIDDEN_SIZE",
    "INTERMEDIATE_SIZE",
    "NUM_HIDDEN_LAYERS",
    "NUM_ATTENTION_HEADS",
    "NUM_KEY_VALUE_HEADS",
    # Tokenizer (necessary for pre-processing)
    "Qwen3VLTokenizer",
    "get_tokenizer",
    "SPECIAL_TOKENS",
    # Core backend types (optional, for advanced usage)
    "Tensor",
    "Module",
    "Linear",
    "Embedding",
    "RMSNorm",
    "GELU",
    "SiLU",
    "Conv2d",
    "ModuleList",
    # GPU Support (NEW!)
    "GPUDetector",
    "GPUInfo",
    "BackendConfig",
    "get_gpu_detector",
    "detect_gpu",
    "get_recommended_backend",
    "is_cuda_available",
    "print_gpu_status",
    "get_gpu_backend_config",
    "configure_gpu_inference",
    "load_cuda_dll",
    "setup_cuda_dll_signatures",
    "get_gpu_memory_info",
    "can_use_gpu_for_inference",
    "auto_configure_device",
    "get_optimal_dll_path",
    "GPU_SUPPORT_AVAILABLE",
]
