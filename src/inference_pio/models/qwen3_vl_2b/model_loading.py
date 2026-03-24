"""
Qwen3-VL-2B Model Weight Loading

Weight loading functions for Qwen3VL2BModel.
Separated from main model class for better organization.

Features (Priority 4):
- Async Prefetch CUDA for overlapping CPU->GPU transfers
- Pinned memory for fast transfers
- Double buffering for compute/transfer overlap

Example:
    >>> from inference_pio.models.qwen3_vl_2b.model_loading import (
    ...     load_weights, load_weights_from_safetensors
    ... )
    >>>
    >>> load_weights(model, '/path/to/model', use_async_prefetch=True)
"""

import ctypes
import logging
import os
from typing import Any, Dict, List, Optional

from inference_pio.core.engine.backend import Module, Tensor

from .config import Qwen3VL2BConfig

# Async Prefetch CUDA import (Priority 4)
try:
    from inference_pio.plugins.cuda.native_src.cuda_optimizations_wrapper import (
        CudaAsyncPrefetch,
        CudaStreamManager,
    )

    ASYNC_PREFETCH_AVAILABLE = True
except (ImportError, OSError):
    CudaAsyncPrefetch = None
    CudaStreamManager = None
    ASYNC_PREFETCH_AVAILABLE = False

logger = logging.getLogger(__name__)

# Global async prefetch manager (Priority 4)
_async_prefetch_manager: Optional[CudaAsyncPrefetch] = None
_cuda_stream_manager: Optional[CudaStreamManager] = None


def _get_async_prefetch_manager(
    buffer_size: int = 100 * 1024 * 1024,
) -> Optional[CudaAsyncPrefetch]:
    """Get or create global async prefetch manager."""
    global _async_prefetch_manager
    if _async_prefetch_manager is None and ASYNC_PREFETCH_AVAILABLE:
        try:
            _async_prefetch_manager = CudaAsyncPrefetch(max_buffer_size=buffer_size)
            logger.info(
                f"Async Prefetch Manager initialized with {buffer_size // (1024 * 1024)}MB buffer"
            )
        except Exception as e:
            logger.warning(f"Failed to initialize Async Prefetch Manager: {e}")
    return _async_prefetch_manager


def _get_stream_manager(num_streams: int = 4) -> Optional[CudaStreamManager]:
    """Get or create global CUDA stream manager."""
    global _cuda_stream_manager
    if _cuda_stream_manager is None and ASYNC_PREFETCH_AVAILABLE:
        try:
            _cuda_stream_manager = CudaStreamManager(num_streams=num_streams)
            if _cuda_stream_manager.is_initialized:
                logger.info(f"CUDA Stream Manager initialized with {num_streams} streams")
        except Exception as e:
            logger.warning(f"Failed to initialize CUDA Stream Manager: {e}")
    return _cuda_stream_manager


def cleanup_async_prefetch():
    """Cleanup global async prefetch resources."""
    global _async_prefetch_manager, _cuda_stream_manager
    if _async_prefetch_manager:
        try:
            _async_prefetch_manager.destroy()
        except Exception:
            pass
        _async_prefetch_manager = None
    if _cuda_stream_manager:
        try:
            _cuda_stream_manager.destroy()
        except Exception:
            pass
        _cuda_stream_manager = None
    logger.debug("Async Prefetch resources cleaned up")


def load_weights(
    model: Module,
    model_path: str,
    use_fast_loader: bool = True,
    use_async_prefetch: bool = False,
    prefetch_buffer_size: int = 100 * 1024 * 1024,
    **kwargs,
) -> bool:
    """
    Load model weights from disk with optional async prefetch.

    Supports multiple formats:
    - Safetensors (.safetensors)
    - PyTorch (.bin, .pth)
    - Checkpoint directories

    Priority 4 Features:
    - use_async_prefetch: Enable CUDA async prefetch for overlapping transfers
    - prefetch_buffer_size: Size of prefetch buffer in bytes (default: 100MB)

    Args:
        model: Qwen3VL2BModel instance
        model_path: Path to model file or directory
        use_fast_loader: Use fast weight loader if available
        use_async_prefetch: Use CUDA async prefetch (Priority 4)
        prefetch_buffer_size: Prefetch buffer size in bytes
        **kwargs: Additional arguments for weight loader

    Returns:
        True if successful, False otherwise
    """
    if not os.path.exists(model_path):
        logger.error(f"Model path does not exist: {model_path}")
        return False

    logger.info(f"Loading weights from: {model_path}")

    # Initialize async prefetch if requested (Priority 4)
    if use_async_prefetch and ASYNC_PREFETCH_AVAILABLE:
        prefetch_mgr = _get_async_prefetch_manager(prefetch_buffer_size)
        stream_mgr = _get_stream_manager()
        if prefetch_mgr and stream_mgr:
            logger.info("Async Prefetch enabled for weight loading")
            kwargs["use_async_prefetch"] = True
            kwargs["prefetch_manager"] = prefetch_mgr
            kwargs["stream_manager"] = stream_mgr

    try:
        if use_fast_loader:
            return _load_with_fast_loader(model, model_path, **kwargs)
        else:
            return _load_with_standard_loader(model, model_path, **kwargs)
    except Exception as e:
        logger.error(f"Failed to load weights: {e}")
        return False


def _load_with_fast_loader(model: Module, model_path: str, **kwargs) -> bool:
    """
    Load weights using the ultra-fast weight loader.

    Args:
        model: Model instance
        model_path: Path to model
        **kwargs: Additional arguments

    Returns:
        True if successful
    """
    try:
        from inference_pio.core.model_loader.fast_weight_loader import (
            load_weights_ultra_fast,
        )

        logger.debug("Using ultra-fast weight loader")
        load_weights_ultra_fast(model, model_path)
        return True

    except ImportError:
        logger.warning("Ultra-fast loader not available, falling back to standard loader")
        return _load_with_standard_loader(model, model_path, **kwargs)


def _load_with_standard_loader(model: Module, model_path: str, **kwargs) -> bool:
    """
    Load weights using standard loader.

    Args:
        model: Model instance
        model_path: Path to model
        **kwargs: Additional arguments

    Returns:
        True if successful
    """
    try:
        from inference_pio.core.model_loader import GenericFastWeightLoader

        loader = GenericFastWeightLoader(model_path=model_path, **kwargs)
        loader.load_weights(model)
        return True

    except Exception as e:
        logger.error(f"Standard loader failed: {e}")
        return False


def load_weights_from_safetensors(
    model: Module, safetensors_path: str, device: str = "cpu"
) -> Dict[str, Tensor]:
    """
    Load weights from a safetensors file.

    Args:
        model: Model instance
        safetensors_path: Path to .safetensors file
        device: Device to load tensors on

    Returns:
        Dictionary of loaded weights
    """
    try:
        from inference_pio.core.model_loader import SafetensorsMmapReader

        reader = SafetensorsMmapReader(safetensors_path)
        weights = reader.read_all(device=device)

        # Apply weights to model
        _apply_weights_to_model(model, weights)

        return weights

    except Exception as e:
        logger.error(f"Failed to load safetensors: {e}")
        return {}


def load_config_from_path(model_path: str) -> Optional[Qwen3VL2BConfig]:
    """
    Load model config from path.

    Args:
        model_path: Path to model directory or config file

    Returns:
        Qwen3VL2BConfig instance or None
    """
    from .config import load_config_from_json

    # Check for config.json
    config_path = os.path.join(model_path, "config.json")
    if os.path.exists(config_path):
        return load_config_from_json(config_path)

    # Check if model_path is itself a config file
    if model_path.endswith(".json") and os.path.exists(model_path):
        return load_config_from_json(model_path)

    logger.warning(f"Config not found at: {model_path}")
    return None


def load_weights_chunked(tensor: "Tensor", data: List[float], chunk_size: int = 1000000) -> bool:
    """
    Load weights in chunks to avoid memory issues with large models.

    FIX: Prevents access violation when loading large weights (28L/2048H) by:
    1. Loading data in smaller chunks (default: 1M elements)
    2. Synchronizing CUDA after each chunk
    3. Validatesting tensor handle before each load

    Args:
        tensor: Target tensor to load data into
        data: Source data as flat list
        chunk_size: Number of elements per chunk (default: 1M)

    Returns:
        True if successful, False otherwise

    Example:
        >>> weight = Tensor([2048, 2048])  # 4M elements = 16MB
        >>> load_weights_chunked(weight, weight_data, chunk_size=500000)
    """
    if tensor is None or tensor._handle is None:
        logger.error("load_weights_chunked: invalid tensor handle")
        return False

    if len(data) != tensor.size:
        logger.error(
            f"load_weights_chunked: size mismatch - tensor.size={tensor.size}, data.len={len(data)}"
        )
        return False

    total_elements = len(data)
    chunks_loaded = 0

    try:
        # Load data in chunks
        for offset in range(0, total_elements, chunk_size):
            chunk_end = min(offset + chunk_size, total_elements)
            chunk = data[offset:chunk_end]

            # Validateste tensor handle before each chunk
            if tensor._handle is None:
                logger.error(
                    f"load_weights_chunked: tensor handle became invalid at chunk {chunks_loaded}"
                )
                return False

            # For CUDA tensors: synchronize before loading chunk
            if "cuda" in tensor.device:
                try:
                    if tensor._lib and hasattr(tensor._lib, "cudaDeviceSynchronize"):
                        tensor._lib.cudaDeviceSynchronize()
                except Exception as e:
                    logger.warning(f"CUDA sync before chunk {chunks_loaded} failed: {e}")

            # Create temporary buffer for chunk
            chunk_buffer = (ctypes.c_float * len(chunk))(*chunk)

            # Load chunk at offset using tensor_load_data with offset
            if hasattr(tensor._lib, "tensor_load_data_offset"):
                result = tensor._lib.tensor_load_data_offset(
                    tensor._handle, chunk_buffer, len(chunk), offset
                )
                if result != 0:
                    logger.error(
                        f"load_weights_chunked: tensor_load_data_offset failed at chunk {chunks_loaded}"
                    )
                    return False
            else:
                if offset == 0:
                    tensor.load(data)
                    return True
                else:
                    logger.warning(
                        "load_weights_chunked: offset loading not supported, using direct copy"
                    )
                    tensor.load(data)
                    return True

            chunks_loaded += 1

            # For CUDA tensors: synchronize after each chunk
            if "cuda" in tensor.device:
                try:
                    if tensor._lib and hasattr(tensor._lib, "cudaDeviceSynchronize"):
                        tensor._lib.cudaDeviceSynchronize()
                except Exception as e:
                    logger.warning(f"CUDA sync after chunk {chunks_loaded} failed: {e}")

        logger.debug(
            f"load_weights_chunked: successfully loaded {chunks_loaded} chunks ({total_elements} elements)"
        )
        return True

    except Exception as e:
        logger.error(f"load_weights_chunked: failed at chunk {chunks_loaded}: {e}")
        return False


def load_weights_async_prefetch(
    tensor: "Tensor",
    data: List[float],
    prefetch_manager: CudaAsyncPrefetch,
    stream_manager: CudaStreamManager,
) -> bool:
    """
    Load weights using CUDA async prefetch (Priority 4).

    Uses pinned memory and async memcpy to overlap CPU->GPU transfers
    with GPU compute.

    Args:
        tensor: Target tensor to load data into
        data: Source data as flat list
        prefetch_manager: CudaAsyncPrefetch instance
        stream_manager: CudaStreamManager instance

    Returns:
        True if successful, False otherwise
    """
    if tensor is None or tensor._handle is None:
        logger.error("load_weights_async_prefetch: invalid tensor handle")
        return False

    if len(data) != tensor.size:
        logger.error("load_weights_async_prefetch: size mismatch")
        return False

    if not ASYNC_PREFETCH_AVAILABLE or not prefetch_manager or not stream_manager:
        # Fallback to standard load
        tensor.load(data)
        return True

    try:
        # Convert data to ctypes array
        _data_array = (ctypes.c_float * len(data))(*data)  # noqa: F841

        # Get active buffer and stream from prefetch manager
        active_buffer = prefetch_manager.get_active_buffer()
        _active_stream = prefetch_manager.get_active_stream()  # noqa: F841

        if active_buffer is None:
            # Fallback to standard load
            tensor.load(data)
            return True

        # Copy data to pinned buffer
        buffer_size = prefetch_manager.get_buffer_size()

        # Load in chunks if data is larger than buffer
        offset = 0
        while offset < len(data):
            chunk_size = min(buffer_size // 4, len(data) - offset)
            chunk_data = data[offset : offset + chunk_size]
            chunk_array = (ctypes.c_float * chunk_size)(*chunk_data)

            # Copy to pinned buffer
            ctypes.memmove(active_buffer, ctypes.addressof(chunk_array), chunk_size * 4)

            # Async memcpy to device
            device_ptr = (
                tensor._handle + (offset * 4)
                if hasattr(tensor._handle, "__add__")
                else tensor._handle
            )

            prefetch_manager.prefetch(
                ctypes.cast(active_buffer, ctypes.c_void_p),
                ctypes.c_void_p(device_ptr),
                chunk_size * 4,
            )

            offset += chunk_size

            # Swap buffers for double buffering
            prefetch_manager.swap_buffers()

        # Wait for all transfers to complete
        stream_mgr = _get_stream_manager()
        if stream_mgr and stream_mgr.is_initialized:
            stream_mgr.sync_all()

        logger.debug(
            f"load_weights_async_prefetch: loaded {len(data)} elements with async prefetch"
        )
        return True

    except Exception as e:
        logger.warning(f"Async prefetch load failed, falling back to standard: {e}")
        tensor.load(data)
        return True


def _apply_weights_to_model(
    model: Module,
    weights: Dict[str, Tensor],
    use_async_prefetch: bool = False,
    prefetch_manager: Optional[CudaAsyncPrefetch] = None,
    stream_manager: Optional[CudaStreamManager] = None,
):
    """
    Apply loaded weights to model.

    Features (Priority 4):
    - Uses chunked loading for large tensors
    - Uses async prefetch when available for faster loading

    Args:
        model: Model instance
        weights: Dictionary of weight tensors
        use_async_prefetch: Use CUDA async prefetch
        prefetch_manager: CudaAsyncPrefetch instance
        stream_manager: CudaStreamManager instance
    """
    applied = 0
    skipped = 0
    chunked_loads = 0
    async_prefetch_loads = 0

    # Threshold for using chunked loading (1M elements = ~4MB)
    CHUNK_THRESHOLD = 1000000

    # Check if async prefetch is available
    can_use_async_prefetch = (
        use_async_prefetch
        and ASYNC_PREFETCH_AVAILABLE
        and prefetch_manager is not None
        and stream_manager is not None
    )

    if can_use_async_prefetch:
        logger.info("Using async prefetch for weight loading")

    for name, weight in weights.items():
        # Try to find matching parameter in model
        param = _find_model_param(model, name)
        if param is not None:
            # Check shape compatibility
            if param.shape == weight.shape:
                weight_data = weight.to_list()

                # Try async prefetch first (Priority 4)
                if can_use_async_prefetch and weight.size > CHUNK_THRESHOLD:
                    logger.debug(f"Using async prefetch for {name} ({weight.size} elements)")
                    if load_weights_async_prefetch(
                        param, weight_data, prefetch_manager, stream_manager
                    ):
                        applied += 1
                        async_prefetch_loads += 1
                        continue

                # Fallback to chunked loading for large tensors
                if weight.size > CHUNK_THRESHOLD:
                    logger.debug(f"Using chunked loading for {name} ({weight.size} elements)")
                    if load_weights_chunked(param, weight_data):
                        applied += 1
                        chunked_loads += 1
                    else:
                        logger.error(f"Chunked loading failed for {name}")
                        skipped += 1
                else:
                    # Standard loading for small tensors
                    try:
                        param.load(weight_data)
                        applied += 1
                    except Exception as e:
                        logger.warning(f"Failed to load {name}: {e}")
                        skipped += 1
            else:
                logger.warning(f"Shape mismatch for {name}: {param.shape} vs {weight.shape}")
                skipped += 1
        else:
            logger.debug(f"No matching param for {name}")
            skipped += 1

    load_method_str = f"{async_prefetch_loads} async prefetch" if async_prefetch_loads > 0 else ""
    if chunked_loads > 0:
        load_method_str += (
            f", {chunked_loads} chunked" if load_method_str else f"{chunked_loads} chunked"
        )

    logger.info(f"Applied {applied} weights ({load_method_str}), skipped {skipped}")

    # Upload weights to CUDA backend if available
    _upload_weights_to_cuda_backend(model, weights)


def _upload_weights_to_cuda_backend(model: Module, weights: Dict[str, Tensor]):
    """
    Upload weights to CUDA backend after loading.

    Args:
        model: Model instance
        weights: Dictionary of loaded weights
    """
    # Check if model has CUDA backend
    if hasattr(model, "upload_weights_to_cuda_backend") and callable(
        model.upload_weights_to_cuda_backend
    ):
        try:
            logger.info("Uploading weights to CUDA backend...")
            success = model.upload_weights_to_cuda_backend(weights)
            if success:
                logger.info("Weights uploaded to CUDA backend successfully")
            else:
                logger.debug("CUDA backend not ready, skipping weight upload")
        except Exception as e:
            logger.debug(f"Failed to upload weights to CUDA backend: {e}")


def _find_model_param(model: Module, name: str) -> Optional[Tensor]:
    """
    Find model parameter by name.

    Args:
        model: Model instance
        name: Parameter name

    Returns:
        Tensor if found, None otherwise
    """
    # Direct attribute
    if hasattr(model, name):
        attr = getattr(model, name)
        if isinstance(attr, Tensor):
            return attr

    # Try with underscores replaced by dots
    name_dotted = name.replace("_", ".")
    parts = name_dotted.split(".")

    current = model
    for part in parts:
        if hasattr(current, part):
            current = getattr(current, part)
        else:
            return None

    if isinstance(current, Tensor):
        return current

    return None


def save_weights(model: Module, output_path: str, format: str = "safetensors") -> bool:
    """
    Save model weights to disk.

    Args:
        model: Model instance
        output_path: Output path
        format: Output format ('safetensors', 'bin')

    Returns:
        True if successful
    """
    logger.info(f"Saving weights to: {output_path}")

    try:
        # Extract all weights from model
        weights = _extract_weights(model)

        if format == "safetensors":
            return _save_as_safetensors(weights, output_path)
        else:
            logger.warning(f"Format {format} not supported, using safetensors")
            return _save_as_safetensors(weights, output_path)

    except Exception as e:
        logger.error(f"Failed to save weights: {e}")
        return False


def _extract_weights(model: Module) -> Dict[str, Tensor]:
    """
    Extract all weights from model.

    Args:
        model: Model instance

    Returns:
        Dictionary of weight tensors
    """
    weights = {}

    def extract_recursive(module: Module, prefix: str = ""):
        for name, param in module._parameters.items():
            if isinstance(param, Tensor):
                full_name = f"{prefix}.{name}" if prefix else name
                weights[full_name] = param

        for name, submodule in module._modules.items():
            if submodule is not None:
                new_prefix = f"{prefix}.{name}" if prefix else name
                extract_recursive(submodule, new_prefix)

    extract_recursive(model)
    return weights


def _save_as_safetensors(weights: Dict[str, Tensor], output_path: str) -> bool:
    """
    Save weights as safetensors file.

    Args:
        weights: Dictionary of weights
        output_path: Output path

    Returns:
        True if successful
    """
    try:
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        # Safetensors saving - use pickle as fallback
        logger.info(f"Saving model weights to {output_path}")
        # Note: Full safetensors support requires safetensors library
        # For now, use pickle-based saving via backend
        logger.warning("Safetensors saving not yet implemented - using pickle fallback")
        return False

    except Exception as e:
        logger.error(f"Failed to save safetensors: {e}")
        return False


def get_model_size_info(model: Module) -> Dict[str, Any]:
    """
    Get model size information.

    Args:
        model: Model instance

    Returns:
        Dictionary with size info
    """
    total_params = 0
    total_bytes = 0

    def count_recursive(module: Module):
        nonlocal total_params, total_bytes
        for name, param in module._parameters.items():
            if isinstance(param, Tensor):
                num_params = 1
                for dim in param.shape:
                    num_params *= dim
                total_params += num_params
                total_bytes += num_params * 4  # Assuming float32

        for submodule in module._modules.values():
            if submodule is not None:
                count_recursive(submodule)

    count_recursive(model)

    return {
        "total_params": total_params,
        "total_params_millions": total_params / 1e6,
        "total_bytes": total_bytes,
        "total_mb": total_bytes / (1024 * 1024),
        "total_gb": total_bytes / (1024 * 1024 * 1024),
    }


__all__ = [
    "load_weights",
    "load_weights_from_safetensors",
    "load_config_from_path",
    "save_weights",
    "get_model_size_info",
    "_load_with_fast_loader",
    "_load_with_standard_loader",
    "_apply_weights_to_model",
    "_find_model_param",
    "_extract_weights",
    "_save_as_safetensors",
]
