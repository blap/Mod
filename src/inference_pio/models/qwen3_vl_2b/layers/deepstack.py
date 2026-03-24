"""
DeepStack Injection for Qwen3-VL

DeepStack injects vision features into the text decoder layers at specific points.
This enables multimodal understanding by interleaving visual and textual information.

Features:
- Flexible injection at multiple decoder layers
- Shape mismatch handling (broadcasting/repetition)
- C++ optimized sequence repetition
- Compatible with vision encoder features

Architecture:
- Vision features extracted by SigLIP2 encoder
- Projected to text hidden dimension
- Injected at configurable decoder layers
- Added to text hidden states with residual connection
"""

import logging
from typing import List, Optional, Tuple

from inference_pio.core.engine.backend import Module, Tensor

logger = logging.getLogger(__name__)


class DeepStackInjection(Module):
    """
    DeepStack injection module for Qwen3-VL.

    Injects vision features into text decoder layers at configurable positions.

    Args:
        config: Model configuration
        vision_hidden_size: Vision feature dimension (default: 1024 for SigLIP2)
        text_hidden_size: Text hidden dimension (default: 2048 for Qwen3-VL)
        injection_layers: List of layer indices for injection (default: [0])
        device: Device to run on ('cpu', 'cuda', 'opencl')
    """

    def __init__(
        self,
        config,
        vision_hidden_size: int = 1024,
        text_hidden_size: int = 2048,
        injection_layers: Optional[List[int]] = None,
        device: str = "cpu",
    ):
        super().__init__()
        self.config = config
        self.vision_hidden_size = vision_hidden_size
        self.text_hidden_size = text_hidden_size
        self.injection_layers = injection_layers or [0]
        self.device = device

        # Projection from vision to text dimension (if needed)
        if vision_hidden_size != text_hidden_size:
            from inference_pio.core.engine.backend import Linear

            self.projection = Linear(vision_hidden_size, text_hidden_size, bias=True)
            self._modules["projection"] = self.projection
        else:
            self.projection = None

        logger.debug(
            f"DeepStackInjection: vision={vision_hidden_size}, "
            f"text={text_hidden_size}, layers={injection_layers}"
        )

    def forward(
        self,
        text_hidden_states: Tensor,
        vision_features: List[Tensor],
        layer_idx: int,
    ) -> Tensor:
        """
        Inject vision features into text hidden states.

        Args:
            text_hidden_states: Text hidden states [B, S_text, D_text]
            vision_features: List of vision feature tensors, one per injection layer
            layer_idx: Current decoder layer index

        Returns:
            Text hidden states with vision injection
        """
        # Check if this layer should receive injection
        if layer_idx not in self.injection_layers:
            return text_hidden_states

        # Get vision features for this layer
        try:
            vis_idx = self.injection_layers.index(layer_idx)
            if vis_idx >= len(vision_features):
                logger.warning(
                    f"Vision features index {vis_idx} out of range "
                    f"(len={len(vision_features)})"
                )
                return text_hidden_states

            vision_feat = vision_features[vis_idx]
        except (ValueError, IndexError):
            logger.warning(f"No vision features for layer {layer_idx}")
            return text_hidden_states

        # Project vision features if dimensions mismatch
        if self.projection is not None:
            vision_feat = self.projection(vision_feat)

        # Inject vision features
        return self._inject_features(text_hidden_states, vision_feat)

    def _inject_features(
        self, text_hidden: Tensor, vision_feat: Tensor
    ) -> Tensor:
        """
        Inject vision features into text hidden states.

        Handles shape mismatches via broadcasting or repetition.

        Args:
            text_hidden: Text hidden states [B, S_text, D]
            vision_feat: Vision features [B, S_vis, D]

        Returns:
            Hidden states with injection
        """
        B_text, S_text, D_text = (
            text_hidden.shape[0],
            text_hidden.shape[1],
            text_hidden.shape[2],
        )
        B_vis, S_vis, D_vis = (
            vision_feat.shape[0],
            vision_feat.shape[1],
            vision_feat.shape[2],
        )

        # Check hidden dimension
        if D_text != D_vis:
            logger.warning(
                f"DeepStack hidden size mismatch: text={D_text}, vision={D_vis}"
            )
            return text_hidden

        # Same shape: direct addition
        if B_text == B_vis and S_text == S_vis:
            return text_hidden + vision_feat

        # Vision sequence shorter: repeat to match
        if B_text == B_vis and S_text % S_vis == 0:
            repeat_factor = S_text // S_vis
            repeated = self._repeat_sequence(vision_feat, repeat_factor, dim=1)
            return text_hidden + repeated

        # Shape mismatch: log warning and skip
        logger.debug(
            f"DeepStack shape mismatch: text={text_hidden.shape}, "
            f"vision={vision_feat.shape}, skipping injection"
        )
        return text_hidden

    def _repeat_sequence(self, x: Tensor, repeat_factor: int, dim: int = 1) -> Tensor:
        """
        Repeat tensor along a dimension using C++ deepstack.

        Args:
            x: Input tensor
            repeat_factor: Number of repetitions
            dim: Dimension to repeat along

        Returns:
            Repeated tensor
        """
        from inference_pio.models.qwen3_vl_2b.ops import deepstack

        shape = x.shape
        B, S, D = shape[0], shape[1], shape[2]
        new_S = S * repeat_factor

        x_list = x.to_list()
        out_list = deepstack.repeat_sequence(x_list, B, S, D, repeat_factor)

        out = Tensor([B, new_S, D])
        out.load(out_list)
        return out


class DeepStackFeatureProcessor(Module):
    """
    Process vision features for DeepStack injection.

    Converts vision encoder output into format suitable for injection.

    Args:
        config: Model configuration
        vision_hidden_size: Vision feature dimension
        text_hidden_size: Text hidden dimension
        num_injection_layers: Number of injection points
    """

    def __init__(
        self,
        config,
        vision_hidden_size: int = 1024,
        text_hidden_size: int = 2048,
        num_injection_layers: int = 1,
        device: str = "cpu",
    ):
        super().__init__()
        self.config = config
        self.vision_hidden_size = vision_hidden_size
        self.text_hidden_size = text_hidden_size
        self.num_injection_layers = num_injection_layers
        self.device = device

        # Projection layer
        from inference_pio.core.engine.backend import Linear

        self.projection = Linear(vision_hidden_size, text_hidden_size, bias=True)
        self._modules["projection"] = self.projection

        # Split vision features across layers (learnable or fixed)
        self.split_strategy = getattr(config, "deepstack_split_strategy", "repeat")

        logger.debug(
            f"DeepStackFeatureProcessor: vision={vision_hidden_size}, "
            f"text={text_hidden_size}, layers={num_injection_layers}"
        )

    def forward(self, vision_features: Tensor) -> List[Tensor]:
        """
        Process vision encoder output into list for injection.

        Args:
            vision_features: Vision encoder output [B, S_vis, D_vis]

        Returns:
            List of vision feature tensors, one per injection layer
        """
        # Project to text dimension
        projected = self.projection(vision_features)

        # Split/repeat for each injection layer
        if self.split_strategy == "repeat":
            # Same features for all layers
            return [projected] * self.num_injection_layers

        elif self.split_strategy == "split":
            # Split features across layers
            B, S, D = projected.shape[0], projected.shape[1], projected.shape[2]
            features_per_layer = S // self.num_injection_layers

            result = []
            for i in range(self.num_injection_layers):
                start = i * features_per_layer
                end = start + features_per_layer
                slice_feat = projected.slice([0, start, 0], [B, features_per_layer, D])
                result.append(slice_feat)

            return result

        else:
            # Default: repeat
            return [projected] * self.num_injection_layers


def create_deepstack_injection(
    config,
    vision_hidden_size: int = 1024,
    text_hidden_size: int = 2048,
    injection_layers: Optional[List[int]] = None,
    device: str = "cpu",
) -> DeepStackInjection:
    """
    Factory function to create DeepStack injection module.

    Args:
        config: Model configuration
        vision_hidden_size: Vision feature dimension
        text_hidden_size: Text hidden dimension
        injection_layers: List of layer indices for injection
        device: Device to run on

    Returns:
        DeepStackInjection instance
    """
    return DeepStackInjection(
        config,
        vision_hidden_size=vision_hidden_size,
        text_hidden_size=text_hidden_size,
        injection_layers=injection_layers,
        device=device,
    )


def create_deepstack_feature_processor(
    config,
    vision_hidden_size: int = 1024,
    text_hidden_size: int = 2048,
    num_injection_layers: int = 1,
    device: str = "cpu",
) -> DeepStackFeatureProcessor:
    """
    Factory function to create DeepStack feature processor.

    Args:
        config: Model configuration
        vision_hidden_size: Vision feature dimension
        text_hidden_size: Text hidden dimension
        num_injection_layers: Number of injection points
        device: Device to run on

    Returns:
        DeepStackFeatureProcessor instance
    """
    return DeepStackFeatureProcessor(
        config,
        vision_hidden_size=vision_hidden_size,
        text_hidden_size=text_hidden_size,
        num_injection_layers=num_injection_layers,
        device=device,
    )


__all__ = [
    "DeepStackInjection",
    "DeepStackFeatureProcessor",
    "create_deepstack_injection",
    "create_deepstack_feature_processor",
]
