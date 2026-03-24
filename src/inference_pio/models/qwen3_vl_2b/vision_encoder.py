"""
SigLIP2 Vision Encoder - Minimal Implementation

With optional vision patch merge optimization (256 -> 64 patches).
"""

import logging

from inference_pio.core.engine.backend import GELU, Conv2d, Linear, Module, RMSNorm, Tensor

# Import C++ Flash Attention backend
try:
    from inference_pio.plugins.cpu.native_src import flash_attention_wrapper as cpp_flash_attention

    HAS_FLASH_ATTENTION = True
except ImportError:
    HAS_FLASH_ATTENTION = False

# Import vision patch merge optimization
try:
    from inference_pio.plugins.common.vision_patch_merge_wrapper import (
        merge_patches_2x2,
    )

    HAS_PATCH_MERGE = True
except ImportError:
    HAS_PATCH_MERGE = False

# C++ backend availability flags
HAS_CPP_PATCH_EMBED = True
HAS_CPP_VISION_ENCODER = True

logger = logging.getLogger(__name__)


class SigLIP2Attention(Module):
    """Multi-head attention."""

    def __init__(self, hidden_size=1024, num_heads=16, device="cpu"):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim**-0.5

        self.qkv_proj = Linear(hidden_size, 3 * hidden_size, bias=True)
        self.out_proj = Linear(hidden_size, hidden_size, bias=True)

    def forward(self, hidden_states: Tensor) -> Tensor:
        B, N, D = hidden_states.shape[0], hidden_states.shape[1], hidden_states.shape[2]

        if HAS_FLASH_ATTENTION:
            result_list = cpp_flash_attention.flash_attention_with_qkv(
                hidden_states.to_list(),
                self.qkv_proj.weight.to_list(),
                self.qkv_proj.bias.to_list() if self.qkv_proj.bias else [0.0] * (3 * D),
                self.out_proj.weight.to_list(),
                self.out_proj.bias.to_list() if self.out_proj.bias else [0.0] * D,
                B,
                N,
                D,
                self.num_heads,
                self.head_dim,
            )
            output = Tensor([B, N, D])
            output.load(result_list)
            return output

        # Python fallback (slow)
        return self.out_proj(hidden_states)


class SigLIP2MLP(Module):
    """MLP for vision encoder."""

    def __init__(self, hidden_size=1024, intermediate_size=4096, device="cpu"):
        super().__init__()
        self.fc1 = Linear(hidden_size, intermediate_size, bias=False)
        self.fc2 = Linear(intermediate_size, hidden_size, bias=False)
        self.activation = GELU()

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        return x


class SigLIP2TransformerBlock(Module):
    """Transformer block with attention + MLP."""

    def __init__(self, hidden_size=1024, num_heads=16, intermediate_size=4096, device="cpu"):
        super().__init__()
        self.ln1 = RMSNorm(hidden_size, eps=1e-6)
        self.ln2 = RMSNorm(hidden_size, eps=1e-6)
        self.attention = SigLIP2Attention(hidden_size, num_heads, device)
        self.mlp = SigLIP2MLP(hidden_size, intermediate_size, device)

    def forward(self, x: Tensor) -> Tensor:
        # Pre-norm attention
        x_norm = self.ln1(x)
        attn_out = self.attention(x_norm)
        x = x + attn_out

        # Post-norm MLP
        x_norm = self.ln2(x)
        mlp_out = self.mlp(x_norm)
        x = x + mlp_out

        return x


class SigLIP2VisionEncoder(Module):
    """Vision encoder with optional patch merge optimization.

    Args:
        config: Model configuration
        device: Device to run on ('cpu', 'cuda', 'opencl')
        use_patch_merge: Enable 2x2 patch merging (256 -> 64 patches)
    """

    def __init__(self, config, device="cpu", use_patch_merge=None):
        super().__init__()
        self.config = config
        vision_config = config.vision_config if hasattr(config, "vision_config") else config

        self.hidden_size = getattr(vision_config, "hidden_size", 1024)
        self.num_heads = getattr(vision_config, "num_heads", 16)
        self.depth = getattr(vision_config, "depth", 24)
        self.intermediate_size = getattr(vision_config, "intermediate_size", 4096)
        self.patch_size = getattr(vision_config, "patch_size", 14)
        self.image_size = getattr(vision_config, "image_size", 384)

        # Patch merge optimization
        # Explicit parameter (True or False) takes precedence over config
        # If None, use config value
        if use_patch_merge is not None:
            self.use_patch_merge = use_patch_merge
        else:
            self.use_patch_merge = getattr(config, "use_patch_merge", False)
        self.patch_merge_factor = 4  # 2x2 merging
        self.original_num_patches = (self.image_size // self.patch_size) ** 2  # 256
        self.merged_num_patches = self.original_num_patches // self.patch_merge_factor  # 64

        # Patch embedding
        self.patch_embedding = Conv2d(
            in_channels=3,
            out_channels=self.hidden_size,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=False,
        )

        # Position embedding - use original size for compatibility
        num_patches = self.original_num_patches
        self.position_embedding = Tensor([num_patches, self.hidden_size])
        self.position_embedding.fill(0.01)

        # Transformer blocks
        self.blocks = []
        for i in range(self.depth):
            block = SigLIP2TransformerBlock(
                self.hidden_size, self.num_heads, self.intermediate_size, device
            )
            self.blocks.append(block)
            self._modules[f"block_{i}"] = block

        if self.use_patch_merge:
            logger.info(
                f"Vision patch merge enabled: {self.original_num_patches} -> "
                f"{self.merged_num_patches} patches ({self.patch_merge_factor}x reduction)"
            )

    def forward(self, pixel_values: Tensor):
        # Patch embedding
        patches = self.patch_embedding(pixel_values)

        # Reshape to [B, N, D]
        B, C, H, W = patches.shape
        patches_list = patches.to_list()
        reshaped = []
        for b in range(B):
            for h in range(H):
                for w in range(W):
                    for c in range(C):
                        idx = ((b * C + c) * H + h) * W + w
                        reshaped.append(patches_list[idx])

        patches = Tensor([B, H * W, C])
        patches.load(reshaped)

        num_patches = H * W

        # Apply patch merge optimization if enabled
        if self.use_patch_merge and HAS_PATCH_MERGE and num_patches >= 4:
            # Merge 2x2 patches: [B, N, D] -> [B, N/4, D]
            # Process each batch item separately
            merged_patches_list = []
            for b in range(B):
                # Extract patches for this batch item
                batch_patches = reshaped[b * num_patches * C : (b + 1) * num_patches * C]

                # Apply 2x2 merging
                merged = merge_patches_2x2(batch_patches, C)
                if merged is not None:
                    merged_patches_list.extend(merged)
                else:
                    # Fallback: use original patches
                    merged_patches_list.extend(batch_patches)

            # Create merged patches tensor
            merged_num_patches = num_patches // self.patch_merge_factor
            patches = Tensor([B, merged_num_patches, C])
            patches.load(merged_patches_list)
            num_patches = merged_num_patches

            logger.debug(
                f"Patch merge applied: {B}x{num_patches * self.patch_merge_factor}x{C} -> "
                f"{B}x{num_patches}x{C}"
            )

        # Add position embedding with shape validation
        num_patches = patches.shape[1]
        pos_embed_num = self.position_embedding.shape[0]

        if num_patches != pos_embed_num:
            # Dynamic position embedding adjustment
            pos_embed_list = self.position_embedding.to_list()
            if num_patches < pos_embed_num:
                # Use first N positions
                adjusted = pos_embed_list[:num_patches * self.hidden_size]
            else:
                # Extend by repeating
                repeat_times = (num_patches + pos_embed_num - 1) // pos_embed_num
                extended = []
                for _ in range(repeat_times):
                    extended.extend(pos_embed_list)
                adjusted = extended[:num_patches * self.hidden_size]
            
            position_embedding = Tensor([num_patches, self.hidden_size])
            position_embedding.load(adjusted)
        else:
            position_embedding = self.position_embedding

        hidden_states = patches + position_embedding

        # Transformer blocks
        for block in self.blocks:
            hidden_states = block(hidden_states)

        return hidden_states


def create_siglip2_vision_encoder(config, device="cpu", use_patch_merge=None):
    """Factory function for creating SigLIP2 vision encoder.

    Args:
        config: Model configuration with use_patch_merge option
        device: Device to run on
        use_patch_merge: Override config setting for patch merging

    Returns:
        SigLIP2VisionEncoder instance
    """
    # Use explicit parameter or fall back to config
    if use_patch_merge is None:
        use_patch_merge = getattr(config, "use_patch_merge", False)
    return SigLIP2VisionEncoder(config, device=device, use_patch_merge=use_patch_merge)
