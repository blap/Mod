"""
Memory-Aware Module Mixin for Layer Offloading

Provides memory estimation and automatic layer allocation capabilities
for neural network modules, enabling efficient GPU/CPU heterogeneous compute.

Features:
- Module memory estimation
- Automatic layer allocation based on VRAM
- Layer movement between devices
- Memory tracking and optimization
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class MemoryAwareModule:
    """
    Mixin class for memory-aware neural network modules.

    This mixin provides capabilities for:
    - Estimating memory usage of modules and layers
    - Auto-allocating layers to optimal devices (GPU/CPU)
    - Moving individual layers between devices
    - Tracking memory consumption

    Usage:
        class MyModel(MemoryAwareModule, Module):
            def __init__(self):
                super().__init__()
                self.layers = ModuleList([...])

            def get_layer(self, idx: int):
                return self.layers[idx]

            def get_num_layers(self) -> int:
                return len(self.layers)

        model = MyModel()
        model.auto_allocate_layers(allocator)
    """

    def __init__(self):
        """Initialize memory tracking."""
        self._memory_cache: Dict[str, int] = {}
        self._layer_devices: Dict[int, str] = {}
        self._total_params: int = 0
        self._initialized = False

    def estimate_module_memory(self, module: Any) -> int:
        """
        Estimate memory usage of a module in bytes.

        Calculatestes memory based on:
        - Parameter tensors (weights, biases)
        - Buffer tensors (registered buffers)
        - Overhead for Python objects (~10%)

        Args:
            module: Module to estimate

        Returns:
            Estimated memory in bytes
        """
        if module is None:
            return 0

        total_bytes = 0

        # Count parameter memory
        if hasattr(module, "parameters"):
            for param in module.parameters():
                if hasattr(param, "size") and hasattr(param, "dtype"):
                    # Get element size based on dtype
                    element_size = self._get_dtype_size(param.dtype)
                    param_bytes = param.size * element_size
                    total_bytes += param_bytes

        # Count buffer memory
        if hasattr(module, "buffers"):
            for buffer in module.buffers():
                if hasattr(buffer, "size") and hasattr(buffer, "dtype"):
                    element_size = self._get_dtype_size(buffer.dtype)
                    buffer_bytes = buffer.size * element_size
                    total_bytes += buffer_bytes

        # Add overhead estimate (10% for Python objects, gradients, etc.)
        overhead = int(total_bytes * 0.1)
        total_bytes += overhead

        return total_bytes

    def _get_dtype_size(self, dtype: Any) -> int:
        """
        Get size in bytes for a data type.

        Args:
            dtype: Data type string or object

        Returns:
            Size in bytes
        """
        dtype_sizes = {
            "float32": 4,
            "float16": 2,
            "bfloat16": 2,
            "int32": 4,
            "int16": 2,
            "int8": 1,
            "uint8": 1,
            "bool": 1,
            "float64": 8,
        }

        # Handle string dtype
        if isinstance(dtype, str):
            return dtype_sizes.get(dtype.lower(), 4)  # Default to float32

        # Handle torch dtype
        if hasattr(dtype, "itemsize"):
            return dtype.itemsize

        # Default to float32
        return 4

    def estimate_layer_memory(self, layer_idx: int) -> int:
        """
        Estimate memory usage of a specific layer.

        Args:
            layer_idx: Index of the layer

        Returns:
            Estimated memory in bytes
        """
        cache_key = f"layer_{layer_idx}"

        if cache_key in self._memory_cache:
            return self._memory_cache[cache_key]

        # Try to get layer-specific estimate
        if hasattr(self, "get_layer_memory_estimate"):
            estimate = self.get_layer_memory_estimate(layer_idx)
            self._memory_cache[cache_key] = estimate
            return estimate

        # Fallback: get layer and estimate
        if hasattr(self, "get_layer"):
            layer = self.get_layer(layer_idx)
            estimate = self.estimate_module_memory(layer)
            self._memory_cache[cache_key] = estimate
            return estimate

        # Final fallback: estimate from total
        if hasattr(self, "get_num_layers"):
            num_layers = self.get_num_layers()
            if num_layers > 0:
                total = self.estimate_module_memory(self)
                estimate = total // num_layers
                self._memory_cache[cache_key] = estimate
                return estimate

        return 0

    def estimate_total_memory(self) -> int:
        """
        Estimate total memory usage of the model.

        Returns:
            Total estimated memory in bytes
        """
        if "total" in self._memory_cache:
            return self._memory_cache["total"]

        total = 0

        # Sum up all layer estimates
        if hasattr(self, "get_num_layers"):
            num_layers = self.get_num_layers()
            for i in range(num_layers):
                total += self.estimate_layer_memory(i)

        # Add non-layer module memory
        if hasattr(self, "_modules"):
            for name, module in self._modules.items():
                if name not in ["layers", "model"]:  # Skip layer containers
                    total += self.estimate_module_memory(module)

        self._memory_cache["total"] = total
        return total

    def auto_allocate_layers(
        self, allocator: Any, device_id: int = 0, layer_memory_override: Optional[int] = None
    ) -> Dict[int, str]:
        """
        Automatically allocate layers to optimal devices.

        Uses the provided allocator to determine which layers
        should be on GPU vs CPU based on available VRAM.

        Args:
            allocator: LayerAllocationManager instance
            device_id: CUDA device ID
            layer_memory_override: Optional override for layer memory estimate

        Returns:
            Dict mapping layer index to device ('cuda:N' or 'cpu')
        """
        if not hasattr(self, "get_num_layers"):
            logger.warning("Model doesn't have get_num_layers(), cannot auto-allocate")
            return {}

        num_layers = self.get_num_layers()

        # Get layer memory estimate
        if layer_memory_override is not None:
            layer_memory = layer_memory_override
        elif hasattr(self, "get_layer_memory_estimate"):
            # Use average of first few layers
            samples = min(3, num_layers)
            total_sample = sum(self.get_layer_memory_estimate(i) for i in range(samples))
            layer_memory = total_sample // samples if samples > 0 else 0
        else:
            layer_memory = self.estimate_layer_memory(0)

        if layer_memory <= 0:
            logger.warning("Could not estimate layer memory, using default")
            layer_memory = 50 * 1024 * 1024  # 50MB default

        # Get allocation from allocator
        allocation = allocator.allocate_layers(
            num_layers=num_layers, layer_memory_bytes=layer_memory, device_id=device_id
        )

        # Store allocation
        self._layer_devices = allocation

        # Actually move layers to their assigned devices
        self._apply_allocation(allocation)

        logger.info(
            f"Auto-allocated {num_layers} layers: "
            f"{sum(1 for d in allocation.values() if d.startswith('cuda'))} on GPU, "
            f"{sum(1 for d in allocation.values() if d == 'cpu')} on CPU"
        )

        return allocation

    def _apply_allocation(self, allocation: Dict[int, str]):
        """
        Apply allocation by moving layers to their assigned devices.

        Args:
            allocation: Dict mapping layer index to device
        """
        if not hasattr(self, "move_layer_to"):
            logger.warning("Model doesn't have move_layer_to(), skipping layer movement")
            return

        for layer_idx, device in allocation.items():
            try:
                self.move_layer_to(layer_idx, device)
            except Exception as e:
                logger.warning(f"Failed to move layer {layer_idx} to {device}: {e}")

    def move_layer_to(self, layer_idx: int, device: str):
        """
        Move a specific layer to a device.

        Override this method in subclasses for custom layer movement logic.

        Args:
            layer_idx: Index of the layer to move
            device: Target device ('cuda:0', 'cpu', etc.)
        """
        if hasattr(self, "get_layer") and hasattr(self, "layers"):
            layer = self.get_layer(layer_idx)
            if hasattr(layer, "to"):
                layer.to(device)
                self._layer_devices[layer_idx] = device
                logger.debug(f"Moved layer {layer_idx} to {device}")

    def get_layer_device(self, layer_idx: int) -> str:
        """
        Get the device for a specific layer.

        Args:
            layer_idx: Index of the layer

        Returns:
            Device string ('cuda:0', 'cpu', etc.)
        """
        return self._layer_devices.get(layer_idx, "cpu")

    def get_gpu_layers(self) -> List[int]:
        """
        Get list of layer indices on GPU.

        Returns:
            List of GPU layer indices
        """
        return [idx for idx, device in self._layer_devices.items() if device.startswith("cuda")]

    def get_cpu_layers(self) -> List[int]:
        """
        Get list of layer indices on CPU.

        Returns:
            List of CPU layer indices
        """
        return [idx for idx, device in self._layer_devices.items() if device == "cpu"]

    def is_layer_on_gpu(self, layer_idx: int) -> bool:
        """
        Check if a layer is on GPU.

        Args:
            layer_idx: Index of the layer

        Returns:
            True if layer is on GPU
        """
        device = self.get_layer_device(layer_idx)
        return device.startswith("cuda")

    def clear_memory_cache(self):
        """Clear the memory estimation cache."""
        self._memory_cache.clear()
        logger.debug("Memory cache cleared")


class ModularLayerContainer(ABC):
    """
    Abstract interface for models that support layer-level operations.

    This interface defines the methods needed for the layer allocation
    system to work with any model architecture.
    """

    @property
    @abstractmethod
    def layers(self) -> Any:
        """Get the layer container (ModuleList, list, etc.)."""

    @property
    @abstractmethod
    def num_layers(self) -> int:
        """Get the number of layers."""

    @abstractmethod
    def get_layer_memory_estimate(self, idx: int) -> int:
        """
        Estimate memory usage of a layer.

        Args:
            idx: Layer index

        Returns:
            Estimated memory in bytes
        """

    @abstractmethod
    def move_layer_to(self, idx: int, device: str):
        """
        Move a layer to a specific device.

        Args:
            idx: Layer index
            device: Target device string
        """

    def get_layer(self, idx: int) -> Any:
        """
        Get a specific layer by index.

        Args:
            idx: Layer index

        Returns:
            Layer module
        """
        if hasattr(self.layers, "__getitem__"):
            return self.layers[idx]
        raise IndexError(f"Layer index {idx} out of range")

    def get_num_layers(self) -> int:
        """Get number of layers (alias for num_layers)."""
        return self.num_layers


__all__ = ["MemoryAwareModule", "ModularLayerContainer"]
