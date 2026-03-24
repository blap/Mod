"""
Qwen3-0.6B Adapter for Generic Layer Allocation

This adapter makes Qwen3-0.6B compatible with the generic layer allocation
system, enabling hybrid GPU/CPU execution for models larger than VRAM.

Implements ModularLayerContainer interface for:
- Layer memory estimation
- Layer movement between devices
- Layer access by index
"""

import logging
from typing import Any, Dict, List

from inference_pio.core.engine.memory_module import ModularLayerContainer

logger = logging.getLogger(__name__)


class Qwen3_0_6BAdapter(ModularLayerContainer):
    """
    Adapter for Qwen3-0.6B model to support generic layer allocation.

    This adapter wraps the Qwen3_0_6B_Model and provides a standardized
    interface for layer-level operations needed by the allocation system.

    Usage:
        model = Qwen3_0_6B_Model(config)
        adapter = Qwen3_0_6BAdapter(model)

        allocator = LayerAllocationManager()
        allocation = allocator.allocate_layers(
            num_layers=adapter.num_layers,
            layer_memory_bytes=adapter.get_layer_memory_estimate(0)
        )

        adapter.apply_allocation(allocation)
    """

    def __init__(self, model: Any):
        """
        Initialize the adapter.

        Args:
            model: Qwen3_0_6B_Model instance to wrap
        """
        self._model = model
        self._layers = None
        self._num_layers = 0
        self._layer_devices: Dict[int, str] = {}

        # Extract layers from model
        self._initialize_layers()

    def _initialize_layers(self):
        """Extract layer references from the model."""
        # Qwen3-0.6B stores decoder layers in model.layers or _model.layers
        if hasattr(self._model, "_model") and hasattr(self._model._model, "layers"):
            self._layers = self._model._model.layers
        elif hasattr(self._model, "model") and hasattr(self._model.model, "layers"):
            self._layers = self._model.model.layers
        elif hasattr(self._model, "layers"):
            self._layers = self._model.layers
        else:
            raise ValueError("Cannot find layers in model")

        # Get layer count
        if hasattr(self._model, "num_hidden_layers"):
            self._num_layers = self._model.num_hidden_layers
        elif hasattr(self._model, "config") and hasattr(self._model.config, "num_hidden_layers"):
            self._num_layers = self._model.config.num_hidden_layers
        elif self._layers is not None:
            self._num_layers = len(self._layers)
        else:
            raise ValueError("Cannot determine number of layers")

        logger.info(f"Qwen3_0_6BAdapter initialized with {self._num_layers} layers")

    @property
    def layers(self) -> Any:
        """Get the layer container."""
        return self._layers

    @property
    def num_layers(self) -> int:
        """Get the number of layers."""
        return self._num_layers

    @property
    def model(self) -> Any:
        """Get the underlying model."""
        return self._model

    def get_layer(self, idx: int) -> Any:
        """
        Get a specific layer by index.

        Args:
            idx: Layer index (0 to num_layers-1)

        Returns:
            Layer module

        Raises:
            IndexError: If idx is out of range
        """
        if idx < 0 or idx >= self._num_layers:
            raise IndexError(f"Layer index {idx} out of range [0, {self._num_layers - 1}]")
        return self._layers[idx]

    def get_layer_memory_estimate(self, layer_idx: int) -> int:
        """
        Estimate memory usage of a specific layer in bytes.

        Calculatestes memory based on:
        - Attention weights (q_proj, k_proj, v_proj, o_proj)
        - MLP weights (gate_proj, up_proj, down_proj)
        - Norm weights (q_norm, k_norm, rms_norm)
        - Overhead (~10%)

        Args:
            layer_idx: Index of the layer

        Returns:
            Estimated memory in bytes
        """
        if layer_idx < 0 or layer_idx >= self._num_layers:
            return 0

        layer = self.get_layer(layer_idx)
        total_bytes = 0

        # Estimate from parameters
        if hasattr(layer, "parameters"):
            for param in layer.parameters():
                if hasattr(param, "size"):
                    # Assume float32 (4 bytes)
                    param_bytes = param.size * 4
                    total_bytes += param_bytes

        # Add 10% overhead for activations, temporary buffers, etc.
        overhead = int(total_bytes * 0.1)
        total_bytes += overhead

        return total_bytes

    def move_layer_to(self, layer_idx: int, device: str):
        """
        Move a specific layer to a device.

        Args:
            layer_idx: Index of the layer to move
            device: Target device ('cuda:0', 'cpu', etc.)
        """
        if layer_idx < 0 or layer_idx >= self._num_layers:
            logger.warning(f"Invalid layer index: {layer_idx}")
            return

        try:
            layer = self.get_layer(layer_idx)

            if hasattr(layer, "to"):
                layer.to(device)
                self._layer_devices[layer_idx] = device
                logger.debug(f"Moved layer {layer_idx} to {device}")

        except Exception as e:
            logger.warning(f"Failed to move layer {layer_idx} to {device}: {e}")

    def apply_allocation(self, allocation: Dict[int, str]):
        """
        Apply a layer allocation by moving layers to their assigned devices.

        Args:
            allocation: Dict mapping layer index to device
        """
        for layer_idx, device in allocation.items():
            self.move_layer_to(layer_idx, device)

        logger.info(
            f"Applied allocation: "
            f"{sum(1 for d in allocation.values() if d.startswith('cuda'))} layers on GPU, "
            f"{sum(1 for d in allocation.values() if d == 'cpu')} layers on CPU"
        )

    def get_layer_device(self, layer_idx: int) -> str:
        """
        Get the current device of a layer.

        Args:
            layer_idx: Layer index

        Returns:
            Device string
        """
        return self._layer_devices.get(layer_idx, "cpu")

    def get_gpu_layers(self) -> List[int]:
        """
        Get list of layer indices currently on GPU.

        Returns:
            List of GPU layer indices
        """
        return [idx for idx, device in self._layer_devices.items() if device.startswith("cuda")]

    def get_cpu_layers(self) -> List[int]:
        """
        Get list of layer indices currently on CPU.

        Returns:
            List of CPU layer indices
        """
        return [idx for idx, device in self._layer_devices.items() if device == "cpu"]

    def estimate_total_memory(self) -> int:
        """
        Estimate total memory usage of all layers.

        Returns:
            Total estimated memory in bytes
        """
        total = 0
        for i in range(self._num_layers):
            total += self.get_layer_memory_estimate(i)
        return total

    def estimate_total_memory_mb(self) -> float:
        """
        Estimate total memory usage in megabytes.

        Returns:
            Total estimated memory in MB
        """
        return self.estimate_total_memory() / (1024 * 1024)


def create_qwen3_0_6b_adapter(model: Any) -> Qwen3_0_6BAdapter:
    """
    Factory function to create a Qwen3-0.6B adapter.

    Args:
        model: Qwen3_0_6B_Model instance

    Returns:
        Configured Qwen3_0_6BAdapter
    """
    return Qwen3_0_6BAdapter(model)


__all__ = ["Qwen3_0_6BAdapter", "create_qwen3_0_6b_adapter"]
