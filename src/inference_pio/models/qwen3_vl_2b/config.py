"""
Qwen3-VL-2B Configuration - Exact Model Architecture

Based on official config.json from H:/Qwen3-VL-2B-Instruct

Architecture Overview:
- Vision Encoder: SigLIP2-based with 24 layers, 1024 hidden size
- MLP Merger: Two-layer MLP for 2x2 visual feature compression
- LLM Decoder: Qwen3 backbone with 28 layers, 2048 hidden size
- DeepStack: Injects visual features into first 3 decoder layers
- Interleaved MRoPE: Balanced frequency allocation for t, h, w dimensions

Example:
    >>> from inference_pio.models.qwen3_vl_2b.config import (
    ...     Qwen3VL2BConfig, VOCAB_SIZE, HIDDEN_SIZE
    ... )
    >>> config = Qwen3VL2BConfig()
    >>> config.vocab_size
    151936
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .config_base import get_default_model_path

# Import centralized constants for DRY principle
from .constants import (
    ATTENTION_BIAS,
    ATTENTION_DROPOUT,
    BOS_TOKEN_ID,
    COMPRESSION_RATIO,
    DEEPSTACK_LAYERS,
    DEEPSTACK_VISUAL_INDEXES,
    DEFAULT_DEVICE,
    DEFAULT_DTYPE,
    ENABLE_ASYNC_MULTIMODAL,
    ENABLE_CONTINUOUS_NAS,
    ENABLE_DISK_OFFLOADING,
    EOS_TOKEN_ID,
    HEAD_DIM,
    HIDDEN_SIZE,
    IMAGE_TOKEN_ID,
    INITIALIZER_RANGE,
    INTERMEDIATE_SIZE,
    MAX_POSITION_EMBEDDINGS,
    MERGER_HIDDEN_ACT,
    MERGER_HIDDEN_SIZE,
    MERGER_INTERMEDIATE_SIZE,
    MERGER_LAYER_NORM_EPS,
    MERGER_MERGED_HIDDEN_SIZE,
    MERGER_VISION_HIDDEN_SIZE,
    MODEL_ARCHITECTURE,
    MODEL_NAME,
    MODEL_TYPE,
    MRope_DIMS,
    MROPE_INTERLEAVED,
    NUM_ATTENTION_HEADS,
    NUM_HIDDEN_LAYERS,
    NUM_KEY_VALUE_HEADS,
    RMS_NORM_EPS,
    ROPE_THETA,
    TIE_WORD_EMBEDDINGS,
    TRANSFORMERS_VERSION,
    USE_CACHE,
    USE_FLASH_ATTENTION_2,
    VIDEO_TOKEN_ID,
    VISION_END_TOKEN_ID,
    VISION_HIDDEN_ACT,
    VISION_HIDDEN_SIZE,
    VISION_IMAGE_SIZE,
    VISION_IN_CHANNELS,
    VISION_INTERMEDIATE_SIZE,
    VISION_LAYER_NORM_EPS,
    VISION_NUM_HEADS,
    VISION_NUM_LAYERS,
    VISION_NUM_POSITION_EMBEDDINGS,
    VISION_PATCH_SIZE,
    VISION_START_TOKEN_ID,
    VOCAB_SIZE,
)


@dataclass
class Qwen3VL2BConfig:
    """Configuration for Qwen3-VL-2B model."""

    # Text Model Architecture
    vocab_size: int = VOCAB_SIZE
    hidden_size: int = HIDDEN_SIZE
    intermediate_size: int = INTERMEDIATE_SIZE
    num_hidden_layers: int = NUM_HIDDEN_LAYERS
    num_attention_heads: int = NUM_ATTENTION_HEADS
    num_key_value_heads: int = NUM_KEY_VALUE_HEADS
    head_dim: int = HEAD_DIM
    rms_norm_eps: float = RMS_NORM_EPS
    rope_theta: float = ROPE_THETA
    max_position_embeddings: int = MAX_POSITION_EMBEDDINGS
    hidden_act: str = "silu"
    attention_bias: bool = ATTENTION_BIAS
    attention_dropout: float = ATTENTION_DROPOUT
    initializer_range: float = INITIALIZER_RANGE
    use_cache: bool = USE_CACHE
    dtype: str = DEFAULT_DTYPE
    bos_token_id: int = BOS_TOKEN_ID
    eos_token_id: int = EOS_TOKEN_ID
    rope_scaling: Dict[str, Any] = field(default_factory=dict)

    # Vision Encoder
    vision_hidden_size: int = VISION_HIDDEN_SIZE
    vision_num_heads: int = VISION_NUM_HEADS
    vision_num_layers: int = VISION_NUM_LAYERS
    vision_intermediate_size: int = VISION_INTERMEDIATE_SIZE
    vision_image_size: int = VISION_IMAGE_SIZE
    vision_patch_size: int = VISION_PATCH_SIZE
    vision_in_channels: int = VISION_IN_CHANNELS
    vision_num_position_embeddings: int = VISION_NUM_POSITION_EMBEDDINGS
    vision_layer_norm_eps: float = VISION_LAYER_NORM_EPS
    vision_hidden_act: str = VISION_HIDDEN_ACT

    # Multimodal Projector (Merger)
    merger_hidden_size: int = MERGER_HIDDEN_SIZE
    merger_intermediate_size: int = MERGER_INTERMEDIATE_SIZE
    merger_vision_hidden_size: int = MERGER_VISION_HIDDEN_SIZE
    merger_merged_hidden_size: int = MERGER_MERGED_HIDDEN_SIZE
    merger_hidden_act: str = MERGER_HIDDEN_ACT
    merger_layer_norm_eps: float = MERGER_LAYER_NORM_EPS
    compression_ratio: int = COMPRESSION_RATIO

    # Patch merge configuration
    use_patch_merge: bool = True
    patch_merge_factor: int = 2

    # DeepStack
    deepstack_layers: List[int] = field(default_factory=lambda: list(range(DEEPSTACK_LAYERS)))
    deepstack_visual_indexes: List[int] = field(default_factory=lambda: list(DEEPSTACK_VISUAL_INDEXES))

    # MRoPE
    mrope_dims: List[int] = field(default_factory=lambda: list(MRope_DIMS))
    mrope_interleaved: bool = MROPE_INTERLEAVED

    # Token IDs
    image_token_id: int = IMAGE_TOKEN_ID
    video_token_id: int = VIDEO_TOKEN_ID
    vision_start_token_id: int = VISION_START_TOKEN_ID
    vision_end_token_id: int = VISION_END_TOKEN_ID

    # Model Info
    model_name: str = MODEL_NAME
    model_architecture: str = MODEL_ARCHITECTURE
    model_type: str = MODEL_TYPE
    transformers_version: str = TRANSFORMERS_VERSION
    tie_word_embeddings: bool = TIE_WORD_EMBEDDINGS

    # Optimization
    use_flash_attention_2: bool = USE_FLASH_ATTENTION_2
    enable_flash_attention_2: bool = USE_FLASH_ATTENTION_2
    enable_disk_offloading: bool = ENABLE_DISK_OFFLOADING
    enable_continuous_nas: bool = ENABLE_CONTINUOUS_NAS
    enable_async_multimodal: bool = ENABLE_ASYNC_MULTIMODAL

    # Device
    backend: str = "cpu"
    device: str = DEFAULT_DEVICE

    # Model Path
    model_path: Optional[str] = None

    # Nested configs for compatibility
    text_config: Optional["Qwen3VLTextConfig"] = None
    vision_config: Optional["Qwen3VLVisionConfig"] = None
    merger_config: Optional["Qwen3VLMergerConfig"] = None

    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        if self.head_dim != self.hidden_size // self.num_attention_heads:
            raise ValueError(
                f"head_dim ({self.head_dim}) must equal hidden_size // num_attention_heads "
                f"({self.hidden_size // self.num_attention_heads})"
            )
        
        # Create nested configs if not provided
        if self.text_config is None:
            self.text_config = Qwen3VLTextConfig(
                vocab_size=self.vocab_size,
                hidden_size=self.hidden_size,
                intermediate_size=self.intermediate_size,
                num_hidden_layers=self.num_hidden_layers,
                num_attention_heads=self.num_attention_heads,
                num_key_value_heads=self.num_key_value_heads,
                head_dim=self.head_dim,
                rms_norm_eps=self.rms_norm_eps,
                rope_theta=self.rope_theta,
                max_position_embeddings=self.max_position_embeddings,
                hidden_act=self.hidden_act,
                attention_bias=self.attention_bias,
                attention_dropout=self.attention_dropout,
                initializer_range=self.initializer_range,
                use_cache=self.use_cache,
                dtype=self.dtype,
                bos_token_id=self.bos_token_id,
                eos_token_id=self.eos_token_id,
                rope_scaling=self.rope_scaling,
            )
        if self.vision_config is None:
            self.vision_config = Qwen3VLVisionConfig(
                hidden_size=self.vision_hidden_size,
                num_heads=self.vision_num_heads,
                num_layers=self.vision_num_layers,
                intermediate_size=self.vision_intermediate_size,
                image_size=self.vision_image_size,
                patch_size=self.vision_patch_size,
                in_channels=self.vision_in_channels,
                num_position_embeddings=self.vision_num_position_embeddings,
                layer_norm_eps=self.vision_layer_norm_eps,
                hidden_act=self.vision_hidden_act,
            )
        if self.merger_config is None:
            self.merger_config = Qwen3VLMergerConfig(
                hidden_size=self.merger_hidden_size,
                intermediate_size=self.merger_intermediate_size,
                vision_hidden_size=self.merger_vision_hidden_size,
                merged_hidden_size=self.merger_merged_hidden_size,
                hidden_act=self.merger_hidden_act,
                layer_norm_eps=self.merger_layer_norm_eps,
                compression_ratio=self.compression_ratio,
            )


def create_qwen3_vl_2b_config(
    # Text Model overrides
    hidden_size: int = HIDDEN_SIZE,
    intermediate_size: int = INTERMEDIATE_SIZE,
    num_hidden_layers: int = NUM_HIDDEN_LAYERS,
    num_attention_heads: int = NUM_ATTENTION_HEADS,
    num_key_value_heads: int = NUM_KEY_VALUE_HEADS,
    head_dim: int = HEAD_DIM,
    vocab_size: int = VOCAB_SIZE,
    rms_norm_eps: float = RMS_NORM_EPS,
    rope_theta: float = ROPE_THETA,
    max_position_embeddings: int = MAX_POSITION_EMBEDDINGS,
    hidden_act: str = "silu",
    attention_bias: bool = ATTENTION_BIAS,
    attention_dropout: float = ATTENTION_DROPOUT,
    initializer_range: float = INITIALIZER_RANGE,
    use_cache: bool = USE_CACHE,
    dtype: str = DEFAULT_DTYPE,
    bos_token_id: int = BOS_TOKEN_ID,
    eos_token_id: int = EOS_TOKEN_ID,
    rope_scaling: Optional[Dict[str, Any]] = None,
    # Direct attributes
    model_path: Optional[str] = None,
    model_name: str = MODEL_NAME,
    architectures: str = MODEL_ARCHITECTURE,
    model_type: str = MODEL_TYPE,
    transformers_version: str = TRANSFORMERS_VERSION,
    image_token_id: int = IMAGE_TOKEN_ID,
    video_token_id: int = VIDEO_TOKEN_ID,
    vision_start_token_id: int = VISION_START_TOKEN_ID,
    vision_end_token_id: int = VISION_END_TOKEN_ID,
    tie_word_embeddings: bool = TIE_WORD_EMBEDDINGS,
    deepstack_layers: Optional[List[int]] = None,
    deepstack_visual_indexes: Optional[List[int]] = None,
    use_flash_attention_2: bool = USE_FLASH_ATTENTION_2,
    enable_flash_attention_2: bool = USE_FLASH_ATTENTION_2,
    enable_disk_offloading: bool = ENABLE_DISK_OFFLOADING,
    enable_continuous_nas: bool = ENABLE_CONTINUOUS_NAS,
    enable_async_multimodal: bool = ENABLE_ASYNC_MULTIMODAL,
    use_patch_merge: bool = True,
    patch_merge_factor: int = 2,
    backend: str = "cpu",
    device: str = DEFAULT_DEVICE,
) -> Qwen3VL2BConfig:
    """
    Create Qwen3VL2BConfig with optional overrides.

    Args:
        hidden_size: Model hidden size (default: 2048)
        intermediate_size: MLP intermediate size (default: 5632)
        num_hidden_layers: Number of decoder layers (default: 28)
        num_attention_heads: Number of attention heads (default: 16)
        num_key_value_heads: Number of KV heads (default: 8)
        head_dim: Head dimension (default: 256)
        vocab_size: Vocabulary size (default: 151936)
        rms_norm_eps: RMS norm epsilon (default: 1e-6)
        rope_theta: RoPE theta (default: 10000.0)
        max_position_embeddings: Max position embeddings (default: 32768)
        hidden_act: Activation function (default: "silu")
        attention_bias: Use attention bias (default: False)
        attention_dropout: Attention dropout (default: 0.0)
        initializer_range: Initializer range (default: 0.02)
        use_cache: Use KV cache (default: True)
        dtype: Data type (default: "float32")
        bos_token_id: BOS token ID (default: 151643)
        eos_token_id: EOS token ID (default: 151645)
        rope_scaling: RoPE scaling config (default: None)
        model_path: Path to model weights (default: None)
        model_name: Model name (default: "Qwen3-VL-2B")
        architectures: Model architecture (default: "qwen3_vl")
        model_type: Model type (default: "vision-language")
        transformers_version: Transformers version (default: "4.37.0")
        image_token_id: Image token ID (default: 151655)
        video_token_id: Video token ID (default: 151656)
        vision_start_token_id: Vision start token ID (default: 151652)
        vision_end_token_id: Vision end token ID (default: 151653)
        tie_word_embeddings: Tie word embeddings (default: False)
        deepstack_layers: Number of DeepStack layers (default: 3)
        deepstack_visual_indexes: Visual indexes for DeepStack (default: [0, 1, 2])
        use_flash_attention_2: Use Flash Attention 2 (default: False)
        enable_flash_attention_2: Enable Flash Attention 2 (default: False)
        enable_disk_offloading: Enable disk offloading (default: False)
        enable_continuous_nas: Enable continuous NAS (default: False)
        enable_async_multimodal: Enable async multimodal (default: True)
        use_patch_merge: Use patch merge (default: True)
        patch_merge_factor: Patch merge factor (default: 2)
        backend: Backend (default: "cpu")
        device: Device (default: "cpu")

    Returns:
        Qwen3VL2BConfig instance
    """
    return Qwen3VL2BConfig(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        rms_norm_eps=rms_norm_eps,
        rope_theta=rope_theta,
        max_position_embeddings=max_position_embeddings,
        hidden_act=hidden_act,
        attention_bias=attention_bias,
        attention_dropout=attention_dropout,
        initializer_range=initializer_range,
        use_cache=use_cache,
        dtype=dtype,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        rope_scaling=rope_scaling,
        model_path=model_path,
        model_name=model_name,
        model_architecture=architectures,
        model_type=model_type,
        transformers_version=transformers_version,
        image_token_id=image_token_id,
        video_token_id=video_token_id,
        vision_start_token_id=vision_start_token_id,
        vision_end_token_id=vision_end_token_id,
        tie_word_embeddings=tie_word_embeddings,
        deepstack_layers=deepstack_layers or list(range(DEEPSTACK_LAYERS)),
        deepstack_visual_indexes=deepstack_visual_indexes or list(DEEPSTACK_VISUAL_INDEXES),
        use_flash_attention_2=use_flash_attention_2,
        enable_flash_attention_2=enable_flash_attention_2,
        enable_disk_offloading=enable_disk_offloading,
        enable_continuous_nas=enable_continuous_nas,
        enable_async_multimodal=enable_async_multimodal,
        use_patch_merge=use_patch_merge,
        patch_merge_factor=patch_merge_factor,
        backend=backend,
        device=device,
    )


__all__ = [
    "Qwen3VL2BConfig",
    "Qwen3VLTextConfig",
    "Qwen3VLVisionConfig",
    "Qwen3VLMergerConfig",
    "create_qwen3_vl_2b_config",
]


@dataclass
class Qwen3VLTextConfig:
    """Configuration for Qwen3-VL text encoder."""

    vocab_size: int = VOCAB_SIZE
    hidden_size: int = HIDDEN_SIZE
    intermediate_size: int = INTERMEDIATE_SIZE
    num_hidden_layers: int = NUM_HIDDEN_LAYERS
    num_attention_heads: int = NUM_ATTENTION_HEADS
    num_key_value_heads: int = NUM_KEY_VALUE_HEADS
    head_dim: int = HEAD_DIM
    rms_norm_eps: float = RMS_NORM_EPS
    rope_theta: float = ROPE_THETA
    max_position_embeddings: int = MAX_POSITION_EMBEDDINGS
    hidden_act: str = "silu"
    attention_bias: bool = ATTENTION_BIAS
    attention_dropout: float = ATTENTION_DROPOUT
    initializer_range: float = INITIALIZER_RANGE
    use_cache: bool = USE_CACHE
    dtype: str = DEFAULT_DTYPE
    bos_token_id: int = BOS_TOKEN_ID
    eos_token_id: int = EOS_TOKEN_ID
    rope_scaling: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Qwen3VLVisionConfig:
    """Configuration for Qwen3-VL vision encoder."""

    hidden_size: int = VISION_HIDDEN_SIZE
    num_heads: int = VISION_NUM_HEADS
    num_layers: int = VISION_NUM_LAYERS
    intermediate_size: int = VISION_INTERMEDIATE_SIZE
    image_size: int = VISION_IMAGE_SIZE
    patch_size: int = VISION_PATCH_SIZE
    in_channels: int = VISION_IN_CHANNELS
    num_position_embeddings: int = VISION_NUM_POSITION_EMBEDDINGS
    layer_norm_eps: float = VISION_LAYER_NORM_EPS
    hidden_act: str = VISION_HIDDEN_ACT


@dataclass
class Qwen3VLMergerConfig:
    """Configuration for Qwen3-VL multimodal projector (merger)."""

    hidden_size: int = MERGER_HIDDEN_SIZE
    intermediate_size: int = MERGER_INTERMEDIATE_SIZE
    vision_hidden_size: int = MERGER_VISION_HIDDEN_SIZE
    merged_hidden_size: int = MERGER_MERGED_HIDDEN_SIZE
    hidden_act: str = MERGER_HIDDEN_ACT
    layer_norm_eps: float = MERGER_LAYER_NORM_EPS
    compression_ratio: int = COMPRESSION_RATIO
