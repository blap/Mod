"""
Vision-Language Merger for Qwen3-VL-2B

Implements the MLP-based Vision-Language Merger with DeepStack support.
The merger compresses 2x2 visual features into 1 visual token using a
two-layer MLP, and supports multi-level feature injection for DeepStack.

Architecture:
1. Main Merger: Compresses final vision features (2x2 -> 1 token)
2. DeepStack Mergers: 3 separate MLPs for injecting features into
   the first 3 decoder layers from vision layers [5, 11, 17]

Reference: Qwen3-VL Technical Report
"""

import logging
from typing import List, Optional, Tuple

from inference_pio.core.engine.backend import Linear, Module, RMSNorm, SiLU, Tensor

logger = logging.getLogger(__name__)


class VisionLanguageMerger(Module):
    """
    Main Vision-Language Merger (MLP-based)

    Compresses 2x2 spatial visual features into 1 visual token
    using a two-layer MLP with SiLU activation.

    Architecture:
        Linear(merged_hidden_size, intermediate_size) -> SiLU -> Linear(intermediate_size, hidden_size)

    Where merged_hidden_size = vision_hidden_size * compression_ratio = 1024 * 4 = 4096

    Args:
        vision_hidden_size: Vision encoder output dimension (1024)
        hidden_size: LLM hidden dimension (2048)
        compression_ratio: Spatial compression ratio (4 = 2x2 -> 1)
        intermediate_size: MLP intermediate dimension (4096)
        layer_norm_eps: Layer normalization epsilon
        device: Device to run on
    """

    def __init__(
        self,
        vision_hidden_size: int = 1024,
        hidden_size: int = 2048,
        compression_ratio: int = 4,
        intermediate_size: int = 4096,
        layer_norm_eps: float = 1e-6,
        device: str = "cpu",
    ):
        super().__init__()
        self.vision_hidden_size = vision_hidden_size
        self.hidden_size = hidden_size
        self.compression_ratio = compression_ratio
        self.intermediate_size = intermediate_size
        self.layer_norm_eps = layer_norm_eps
        self.device = device

        # After spatial merge: 1024 * 4 = 4096
        self.merged_hidden_size = vision_hidden_size * compression_ratio  # 4096

        # Two-layer MLP for projection
        # First layer: merged_hidden (4096) -> intermediate (4096)
        # Note: Original Qwen3-VL uses bias=True for merger Linear layers
        self.linear1 = Linear(self.merged_hidden_size, intermediate_size, bias=True)

        # Activation: SiLU (matches Qwen3 text MLP)
        self.activation = SiLU()

        # Second layer: intermediate (4096) -> hidden (2048)
        self.linear2 = Linear(intermediate_size, hidden_size, bias=True)

        # Output normalization
        self.norm = RMSNorm(hidden_size, eps=layer_norm_eps)

        # Register submodules
        self._modules["linear1"] = self.linear1
        self._modules["activation"] = self.activation
        self._modules["linear2"] = self.linear2
        self._modules["norm"] = self.norm

    def forward(self, vision_features: Tensor) -> Tensor:
        """
        Project vision features to LLM hidden space.

        Args:
            vision_features: Vision encoder output [B, N, vision_hidden_size]

        Returns:
            Projected features [B, N, hidden_size]
        """
        # FIX: Validateste and reshape input if needed
        # Expected shape: [B, N, vision_hidden_size * compression_ratio] after spatial merge
        # or [B, N, vision_hidden_size] before spatial merge
        input_shape = vision_features.shape
        if len(input_shape) != 3:
            raise ValueError(f"Vision features must be 3D, got {len(input_shape)}D: {input_shape}")

        B, N, C = input_shape
        expected_C = self.merged_hidden_size  # vision_hidden_size * compression_ratio = 4096

        # Handle shape mismatch by reshaping or errorr
        if C != expected_C:
            # Try to reshape if total elements match
            if B * N * C == B * N * expected_C:
                # Reshape to expected dimensions
                vision_features = vision_features.reshape([B, N, expected_C])
            elif C * self.compression_ratio == expected_C:
                # Features need spatial merge (2x2 -> 4x)
                # Reshape [B, N, C] -> [B, N/4, C*4]
                new_N = N // self.compression_ratio
                if new_N * self.compression_ratio == N:
                    # Reshape and merge spatial dimensions
                    data = vision_features.to_list()
                    merged_data = []
                    for i in range(0, N, self.compression_ratio):
                        chunk = data[i * C * B : (i + self.compression_ratio) * C * B]
                        # Merge 4 consecutive tokens into 1
                        for b in range(B):
                            merged = []
                            for j in range(self.compression_ratio):
                                start = (b * self.compression_ratio + j) * C
                                merged.extend(chunk[start : start + C])
                            merged_data.extend(merged)
                    # Create new tensor
                    from inference_pio.core.engine.backend import Tensor

                    vision_features = Tensor([B, new_N, expected_C], device=vision_features.device)
                    vision_features.load(merged_data)
                else:
                    raise ValueError(
                        f"Cannot reshape vision features: N={N} not divisible by "
                        f"compression_ratio={self.compression_ratio}"
                    )
            else:
                raise ValueError(
                    f"Linear shape mismatch: expected last dim {expected_C}, got {C}. "
                    f"Input shape: {input_shape}, expected: [B, N, {expected_C}]"
                )

        # First projection
        x = self.linear1(vision_features)

        # SiLU activation
        x = self.activation(x)

        # Second projection
        x = self.linear2(x)

        # Normalization
        x = self.norm(x)

        return x


class DeepStackMerger(Module):
    """
    DeepStack Merger for multi-level feature injection.

    Each DeepStack merger projects features from a specific vision
    encoder layer into the LLM hidden space for injection into
    corresponding decoder layers.

    Architecture:
        Linear(merged_hidden_size, intermediate_size) -> SiLU -> Linear(intermediate_size, hidden_size)

    Where merged_hidden_size = vision_hidden_size * compression_ratio = 1024 * 4 = 4096

    Args:
        vision_hidden_size: Vision encoder feature dimension
        hidden_size: LLM hidden dimension
        intermediate_size: MLP intermediate dimension
        compression_ratio: Spatial compression ratio
        layer_norm_eps: Layer normalization epsilon
        device: Device to run on
    """

    def __init__(
        self,
        vision_hidden_size: int = 1024,
        hidden_size: int = 2048,
        intermediate_size: int = 4096,
        compression_ratio: int = 4,
        layer_norm_eps: float = 1e-6,
        device: str = "cpu",
    ):
        super().__init__()
        self.vision_hidden_size = vision_hidden_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.compression_ratio = compression_ratio
        self.device = device

        # After spatial merge: 1024 * 4 = 4096
        self.merged_hidden_size = vision_hidden_size * compression_ratio  # 4096

        # Two-layer MLP
        # Note: Original Qwen3-VL uses bias=True for merger Linear layers
        self.linear1 = Linear(self.merged_hidden_size, intermediate_size, bias=True)
        self.activation = SiLU()
        self.linear2 = Linear(intermediate_size, hidden_size, bias=True)
        self.norm = RMSNorm(hidden_size, eps=layer_norm_eps)

        self._modules["linear1"] = self.linear1
        self._modules["activation"] = self.activation
        self._modules["linear2"] = self.linear2
        self._modules["norm"] = self.norm

    def forward(self, vision_features: Tensor) -> Tensor:
        """
        Project vision features for DeepStack injection.

        Args:
            vision_features: Vision features from specific layer [B, N, vision_hidden]

        Returns:
            Projected features [B, N, hidden_size]
        """
        # FIX: Validateste and reshape input if needed (same as VisionLanguageMerger)
        input_shape = vision_features.shape
        if len(input_shape) != 3:
            raise ValueError(f"Vision features must be 3D, got {len(input_shape)}D: {input_shape}")

        B, N, C = input_shape
        expected_C = self.merged_hidden_size  # vision_hidden_size * compression_ratio = 4096

        # Handle shape mismatch by reshaping or errorr
        if C != expected_C:
            if B * N * C == B * N * expected_C:
                vision_features = vision_features.reshape([B, N, expected_C])
            elif C * self.compression_ratio == expected_C:
                new_N = N // self.compression_ratio
                if new_N * self.compression_ratio == N:
                    data = vision_features.to_list()
                    merged_data = []
                    for i in range(0, N, self.compression_ratio):
                        chunk = data[i * C * B : (i + self.compression_ratio) * C * B]
                        for b in range(B):
                            merged = []
                            for j in range(self.compression_ratio):
                                start = (b * self.compression_ratio + j) * C
                                merged.extend(chunk[start : start + C])
                            merged_data.extend(merged)
                    from inference_pio.core.engine.backend import Tensor

                    vision_features = Tensor([B, new_N, expected_C], device=vision_features.device)
                    vision_features.load(merged_data)
                else:
                    raise ValueError(
                        f"Cannot reshape vision features: N={N} not divisible by "
                        f"compression_ratio={self.compression_ratio}"
                    )
            else:
                raise ValueError(
                    f"Linear shape mismatch: expected last dim {expected_C}, got {C}. "
                    f"Input shape: {input_shape}, expected: [B, N, {expected_C}]"
                )

        x = self.linear1(vision_features)
        x = self.activation(x)
        x = self.linear2(x)
        x = self.norm(x)
        return x


class DeepStackManager(Module):
    """
    DeepStack Manager for multi-level feature injection.

    Manages 3 separate DeepStack mergers that project features from
    vision encoder layers [5, 11, 17] for injection into decoder
    layers [0, 1, 2].

    DeepStack Mechanism:
    1. Extract features from 3 vision encoder layers
    2. Project each level to LLM hidden space
    3. Inject into corresponding decoder layers via addition

    Args:
        vision_hidden_size: Vision encoder feature dimension
        hidden_size: LLM hidden dimension
        intermediate_size: MLP intermediate dimension
        deepstack_layers: Decoder layers for injection [0, 1, 2]
        visual_indexes: Vision layers to extract from [5, 11, 17]
        layer_norm_eps: Layer normalization epsilon
        device: Device to run on
    """

    def __init__(
        self,
        vision_hidden_size: int = 1024,
        hidden_size: int = 2048,
        intermediate_size: int = 4096,
        deepstack_layers: Optional[List[int]] = None,
        visual_indexes: Optional[List[int]] = None,
        layer_norm_eps: float = 1e-6,
        device: str = "cpu",
    ):
        super().__init__()
        self.vision_hidden_size = vision_hidden_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.deepstack_layers = deepstack_layers or [0, 1, 2]
        self.visual_indexes = visual_indexes or [5, 11, 17]
        self.device = device

        # Validateste configurestion
        if len(self.deepstack_layers) != len(self.visual_indexes):
            raise ValueError(
                f"deepstack_layers ({len(self.deepstack_layers)}) must match "
                f"visual_indexes ({len(self.visual_indexes)})"
            )

        # Create 3 DeepStack mergers (one for each level)
        self.num_levels = len(self.deepstack_layers)
        self.mergers = []

        for i in range(self.num_levels):
            merger = DeepStackMerger(
                vision_hidden_size=vision_hidden_size,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                layer_norm_eps=layer_norm_eps,
                device=device,
            )
            self.mergers.append(merger)
            self._modules[f"deepstack_merger_{i}"] = merger

        logger.info(
            f"DeepStackManager initialized with {self.num_levels} levels: "
            f"vision layers {self.visual_indexes} -> decoder layers {self.deepstack_layers}"
        )

    def forward(self, vision_features: List[Tensor], decoder_layer_idx: int) -> Optional[Tensor]:
        """
        Get DeepStack injection for a specific decoder layer.

        Args:
            vision_features: List of vision features from different layers
            decoder_layer_idx: Current decoder layer index

        Returns:
            Features to inject, or None if not a DeepStack layer
        """
        # Check if this is a DeepStack layer
        if decoder_layer_idx not in self.deepstack_layers:
            return None

        # Get the corresponding merger index
        merger_idx = self.deepstack_layers.index(decoder_layer_idx)

        # Get the corresponding vision layer index
        vision_idx = self.visual_indexes[merger_idx]

        # Check if we have features from this vision layer
        if vision_idx >= len(vision_features) or vision_features[vision_idx] is None:
            logger.warning(
                f"Missing vision features for layer {vision_idx}, "
                f"skipping DeepStack injection for decoder layer {decoder_layer_idx}"
            )
            return None

        # Project and return features
        merger = self.mergers[merger_idx]
        projected = merger(vision_features[vision_idx])

        return projected

    def inject(
        self, hidden_states: Tensor, vision_features: List[Tensor], decoder_layer_idx: int
    ) -> Tensor:
        """
        Inject DeepStack features into hidden states.

        Args:
            hidden_states: Current decoder hidden states [B, S, hidden_size]
            vision_features: List of vision features from different layers
            decoder_layer_idx: Current decoder layer index

        Returns:
            Hidden states with DeepStack injection
        """
        # Get injection features
        injection = self.forward(vision_features, decoder_layer_idx)

        if injection is None:
            return hidden_states

        # Handle shape mismatch
        # Vision features may have different sequence length than text
        # Options:
        # 1. Broadcast addition if vision seq divides text seq
        # 2. Concatenate vision tokens with text tokens
        # 3. Cross-attention style injection

        B_text, S_text, H_text = (
            hidden_states.shape[0],
            hidden_states.shape[1],
            hidden_states.shape[2],
        )
        B_vis, S_vis, H_vis = injection.shape[0], injection.shape[1], injection.shape[2]

        if H_text != H_vis:
            logger.warning(
                f"Hidden size mismatch: text={H_text}, vision={H_vis}, skipping injection"
            )
            return hidden_states

        # Simple addition if shapes match
        if B_text == B_vis and S_text == S_vis:
            return hidden_states + injection

        # If vision sequence is shorter, broadcast or repeat
        if B_text == B_vis and S_text % S_vis == 0:
            # Repeat vision tokens to match text length
            repeat_factor = S_text // S_vis
            repeated = self._repeat_sequence(injection, repeat_factor, dim=1)
            return hidden_states + repeated

        # If shapes are incompatible, skip injection
        logger.warning(
            f"Shape mismatch for DeepStack injection: "
            f"text={hidden_states.shape}, vision={injection.shape}, skipping"
        )
        return hidden_states

    def _repeat_sequence(self, x: Tensor, repeat_factor: int, dim: int = 1) -> Tensor:
        """Repeat tensor along a dimension using C++ deepstack."""
        from inference_pio.models.qwen3_vl_2b.ops import deepstack

        shape = x.shape
        B, S, H = shape[0], shape[1], shape[2]
        new_S = S * repeat_factor

        x_list = x.to_list()
        out_list = deepstack.repeat_sequence(x_list, B, S, H, repeat_factor)

        out = Tensor([B, new_S, H])
        out.load(out_list)
        return out


class MultiLevelVisionFeatureExtractor(Module):
    """
    Extract and manage multi-level features from vision encoder.

    Collects features from specific vision encoder layers for
    DeepStack injection.

    Args:
        visual_indexes: List of vision layer indexes to extract from
    """

    def __init__(self, visual_indexes: Optional[List[int]] = None):
        super().__init__()
        self.visual_indexes = visual_indexes or [5, 11, 17]
        self.num_levels = len(self.visual_indexes)
        self.features: List[Optional[Tensor]] = []

    def reset(self):
        """Reset stored features."""
        self.features = [None] * self.num_levels

    def collect(self, layer_idx: int, features: Tensor) -> bool:
        """
        Collect features from a vision encoder layer.

        Args:
            layer_idx: Vision layer index
            features: Features to store

        Returns:
            True if features were collected
        """
        if layer_idx in self.visual_indexes:
            idx = self.visual_indexes.index(layer_idx)
            self.features[idx] = features
            return True
        return False

    def get_features(self) -> List[Optional[Tensor]]:
        """Get all collected features."""
        return self.features

    def get_feature(self, vision_layer_idx: int) -> Optional[Tensor]:
        """Get features from a specific vision layer."""
        if vision_layer_idx in self.visual_indexes:
            idx = self.visual_indexes.index(vision_layer_idx)
            return self.features[idx]
        return None


class Qwen3VLMultimodalProjector(Module):
    """
    Complete Multimodal Projector for Qwen3-VL.

    Combines:
    1. Main Vision-Language Merger for final vision features
    2. DeepStack Manager for multi-level feature injection

    Args:
        config: Qwen3VL2BConfig or merger_config from it
        device: Device to run on
    """

    def __init__(self, config, device: str = "cpu"):
        super().__init__()
        self.device = device

        # Extract configurestion
        if hasattr(config, "merger_config"):
            merger_config = config.merger_config
            vision_config = config.vision_config
        else:
            # Fallback to direct attributes
            merger_config = config
            vision_config = config

        # Get parameters
        vision_hidden_size = getattr(vision_config, "hidden_size", 1024)
        hidden_size = getattr(merger_config, "hidden_size", 2048)
        intermediate_size = getattr(merger_config, "intermediate_size", 4096)
        compression_ratio = getattr(merger_config, "compression_ratio", 4)
        layer_norm_eps = getattr(merger_config, "layer_norm_eps", 1e-6)

        # DeepStack configurestion
        deepstack_layers = getattr(config, "deepstack_layers", [0, 1, 2])
        visual_indexes = getattr(config, "deepstack_visual_indexes", [5, 11, 17])
        if hasattr(vision_config, "deepstack_visual_indexes"):
            visual_indexes = vision_config.deepstack_visual_indexes

        # Main merger
        self.main_merger = VisionLanguageMerger(
            vision_hidden_size=vision_hidden_size,
            hidden_size=hidden_size,
            compression_ratio=compression_ratio,
            intermediate_size=intermediate_size,
            layer_norm_eps=layer_norm_eps,
            device=device,
        )

        # DeepStack manager
        self.deepstack_manager = DeepStackManager(
            vision_hidden_size=vision_hidden_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            deepstack_layers=deepstack_layers,
            visual_indexes=visual_indexes,
            layer_norm_eps=layer_norm_eps,
            device=device,
        )

        # Feature extractor
        self.feature_extractor = MultiLevelVisionFeatureExtractor(visual_indexes=visual_indexes)

        # Register submodules
        self._modules["main_merger"] = self.main_merger
        self._modules["deepstack_manager"] = self.deepstack_manager
        self._modules["feature_extractor"] = self.feature_extractor

        logger.info(
            f"Qwen3VLMultimodalProjector initialized: "
            f"vision_hidden={vision_hidden_size}, hidden={hidden_size}, "
            f"deepstack_layers={deepstack_layers}, visual_indexes={visual_indexes}"
        )

    def forward(
        self,
        vision_features: Tensor,
        multi_level_features: Optional[List[Tensor]] = None,
        decoder_layer_idx: Optional[int] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """
        Project vision features with optional DeepStack injection.

        Args:
            vision_features: Final vision encoder output [B, N, vision_hidden]
            multi_level_features: List of features from intermediate vision layers
            decoder_layer_idx: Current decoder layer (for DeepStack)

        Returns:
            Tuple of (projected_features, deepstack_injection)
        """
        # Main projection
        projected = self.main_merger(vision_features)

        # DeepStack injection
        deepstack_injection = None
        if decoder_layer_idx is not None and multi_level_features is not None:
            deepstack_injection = self.deepstack_manager.inject(
                Tensor([1, 1, 1]),  # Dummy, not used for shape calculatestion
                multi_level_features,
                decoder_layer_idx,
            )

        return projected, deepstack_injection

    def merge(self, vision_features: Tensor) -> Tensor:
        """
        Simple merge without DeepStack.

        Args:
            vision_features: Vision encoder output

        Returns:
            Projected features
        """
        return self.main_merger(vision_features)

    def get_deepstack_injection(
        self, multi_level_features: List[Tensor], decoder_layer_idx: int
    ) -> Optional[Tensor]:
        """
        Get DeepStack injection for a specific decoder layer.

        Args:
            multi_level_features: Features from vision layers
            decoder_layer_idx: Decoder layer index

        Returns:
            Injection tensor or None
        """
        return self.deepstack_manager.forward(multi_level_features, decoder_layer_idx)


def create_vision_language_merger(
    vision_hidden_size: int = 1024,
    hidden_size: int = 2048,
    intermediate_size: int = 4096,
    device: str = "cpu",
) -> VisionLanguageMerger:
    """Factory function for VisionLanguageMerger."""
    return VisionLanguageMerger(
        vision_hidden_size=vision_hidden_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        device=device,
    )


def create_deepstack_manager(
    vision_hidden_size: int = 1024,
    hidden_size: int = 2048,
    intermediate_size: int = 4096,
    deepstack_layers: List[int] = None,
    visual_indexes: List[int] = None,
    device: str = "cpu",
) -> DeepStackManager:
    """Factory function for DeepStackManager."""
    return DeepStackManager(
        vision_hidden_size=vision_hidden_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        deepstack_layers=deepstack_layers,
        visual_indexes=visual_indexes,
        device=device,
    )


def create_multimodal_projector(config, device: str = "cpu") -> Qwen3VLMultimodalProjector:
    """Factory function for Qwen3VLMultimodalProjector."""
    return Qwen3VLMultimodalProjector(config, device)


__all__ = [
    "VisionLanguageMerger",
    "DeepStackMerger",
    "DeepStackManager",
    "MultiLevelVisionFeatureExtractor",
    "Qwen3VLMultimodalProjector",
    "create_vision_language_merger",
    "create_deepstack_manager",
    "create_multimodal_projector",
]
