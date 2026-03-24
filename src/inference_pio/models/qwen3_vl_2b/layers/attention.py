"""
Qwen3-VL-2B Grouped Query Attention (GQA) Layer

Implements GQA with:
- Multi-Head Attention
- Flash Attention support
- Attention Tensor Direct (C++ optimization)
- Interleaved MRoPE integration
- KV Cache support

Architecture:
- 16 Q heads, 8 KV heads (GQA ratio 2:1)
- 128 head dimension
- QK-Norm for stability
"""

import ctypes
import logging
from pathlib import Path
from typing import List, Optional, Tuple

from inference_pio.core.engine.backend import Module, Tensor, scaled_dot_product_attention

logger = logging.getLogger(__name__)


class Qwen3VLGQAAttention(Module):
    """
    Grouped Query Attention with Interleaved MRoPE for Qwen3-VL.

    GQA reduced memory bandwidth by sharing KV heads across Q heads.
    For Qwen3-VL: 16 Q heads, 8 KV heads (2 Q heads per KV head).

    Args:
        config: Model configuration
        device: Device to run on
        skip_init: If True, skip weight initialization (faster)
        use_rope_cache: Use singleton RoPE cache
    """

    def __init__(
        self,
        config,
        device: str = "cpu",
        skip_init: bool = True,
        use_rope_cache: bool = True,
    ):
        super().__init__()
        self.device = device

        # Lazy imports
        from inference_pio.core.engine.backend import Embedding, Linear, RMSNorm

        self.Linear = Linear
        self.Embedding = Embedding
        self.RMSNorm = RMSNorm

        # Extract configuration
        if hasattr(config, "text_config"):
            text_config = config.text_config
        else:
            text_config = config

        self.hidden_size = getattr(text_config, "hidden_size", 2048)
        self.num_heads = getattr(text_config, "num_attention_heads", 16)
        self.num_kv_heads = getattr(text_config, "num_key_value_heads", 8)
        self.head_dim = getattr(text_config, "head_dim", 128)
        self.max_position_embeddings = getattr(text_config, "max_position_embeddings", 262144)
        self.rope_theta = getattr(text_config, "rope_theta", 5000000.0)
        self.attention_bias = getattr(text_config, "attention_bias", False)
        self.rms_norm_eps = getattr(text_config, "rms_norm_eps", 1e-6)

        # GQA group size
        self.group_size = self.num_heads // self.num_kv_heads

        # QKV projections (separate for official config)
        self.q_proj = self.Linear(
            self.hidden_size,
            self.num_heads * self.head_dim,
            bias=self.attention_bias,
        )
        self.k_proj = self.Linear(
            self.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=self.attention_bias,
        )
        self.v_proj = self.Linear(
            self.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=self.attention_bias,
        )

        # Output projection
        self.o_proj = self.Linear(
            self.num_heads * self.head_dim,
            self.hidden_size,
            bias=self.attention_bias,
        )

        # QK-Norm (Qwen3 feature)
        self.q_norm = self.RMSNorm(self.head_dim, eps=self.rms_norm_eps)
        self.k_norm = self.RMSNorm(self.head_dim, eps=self.rms_norm_eps)

        # Interleaved MRoPE - Use singleton cache to avoid recomputation
        if use_rope_cache:
            from .mrope import get_rope_cache

            self.rotary_emb = get_rope_cache(config, device=device)
        else:
            from .mrope import Qwen3VLRotaryEmbedding

            self.rotary_emb = Qwen3VLRotaryEmbedding(text_config, device=device)

        # Attention scale
        self.scale = self.head_dim**-0.5

        # Flash Attention support (enabled by default)
        self.use_flash_attn = getattr(config, "use_flash_attention_2", True)

        # Attention Tensor Direct - Load C++ library for optimized attention
        self.use_attention_tensor_direct = False
        self._attention_lib = None
        self._load_attention_library()

        # Register submodules
        self._modules["q_proj"] = self.q_proj
        self._modules["k_proj"] = self.k_proj
        self._modules["v_proj"] = self.v_proj
        self._modules["o_proj"] = self.o_proj
        self._modules["q_norm"] = self.q_norm
        self._modules["k_norm"] = self.k_norm
        self._modules["rotary_emb"] = self.rotary_emb

        logger.debug(
            f"Qwen3VLGQAAttention: hidden={self.hidden_size}, "
            f"q_heads={self.num_heads}, kv_heads={self.num_kv_heads}, "
            f"group_size={self.group_size}, head_dim={self.head_dim}, "
            f"flash_attn={self.use_flash_attn}"
        )

    def _load_attention_library(self):
        """Load C++ attention library if available."""
        try:
            lib_path = (
                Path(__file__).parent.parent.parent.parent
                / "plugins"
                / "common"
                / "libattention_tensor_direct.dll"
            )
            if lib_path.exists():
                self._attention_lib = ctypes.CDLL(str(lib_path))
                self._attention_lib.attention_tensor_direct.argtypes = [
                    ctypes.POINTER(ctypes.c_float),  # q_ptr
                    ctypes.POINTER(ctypes.c_float),  # k_ptr
                    ctypes.POINTER(ctypes.c_float),  # v_ptr
                    ctypes.POINTER(ctypes.c_float),  # out_ptr
                    ctypes.c_int,  # num_heads
                    ctypes.c_int,  # seq_len
                    ctypes.c_int,  # head_dim
                    ctypes.c_float,  # scale
                ]
                self._attention_lib.attention_tensor_direct.restype = None
                self.use_attention_tensor_direct = True
                logger.debug("Attention Tensor Direct (C++) loaded successfully")
        except Exception as e:
            logger.debug(f"Attention Tensor Direct not available: {e}")
            self.use_attention_tensor_direct = False

    def _repeat_kv(self, x: Tensor, n_rep: int) -> Tensor:
        """
        Repeat KV heads for GQA using optimized C++ library.

        Args:
            x: KV tensor [B, S, KV_H, D]
            n_rep: Number of repetitions (group_size)

        Returns:
            Repeated tensor [B, S, H, D]
        """
        if n_rep == 1:
            return x

        B, S, KV_H, D = x.shape[0], x.shape[1], x.shape[2], x.shape[3]
        H = KV_H * n_rep

        # Create output tensor
        out = Tensor([B, S, H, D], device=x.device)

        # Use optimized C++ library
        from inference_pio.models.qwen3_vl_2b.ops import gqa

        # Flatten tensor data for GQA library
        x_list = x.to_list()

        def flatten(lst):
            result = []
            for item in lst:
                if isinstance(item, list):
                    result.extend(flatten(item))
                else:
                    result.append(item)
            return result

        x_flat = flatten(x_list)
        output = gqa.repeat_kv_heads(x_flat, B, S, KV_H, D, n_rep)
        out.load(output)

        return out

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        past_key_value: Optional[Tuple[Tensor, Tensor]] = None,
        use_cache: bool = False,
        cache_position: int = 0,
        position_type: str = "1d",
        grid_thw: Optional[Tuple[int, int, int]] = None,
    ) -> Tuple[Tensor, Optional[Tuple[Tensor, Tensor]]]:
        """
        GQA forward pass with Interleaved MRoPE.

        Args:
            hidden_states: Input [B, S, D]
            attention_mask: Optional attention mask
            position_ids: Optional position IDs [S, 3]
            past_key_value: Optional KV cache
            use_cache: Whether to use KV cache
            cache_position: Current position in cache
            position_type: Type of positions ('1d', '2d', '3d')
            grid_thw: Grid dimensions for 2D/3D inputs

        Returns:
            Tuple of (output, present_key_value)
        """
        # Check tensor dimensions to prevent CUDA memory errors
        if len(hidden_states.shape) < 3:
            raise ValueError(f"hidden_states must be 3D tensor, got shape {hidden_states.shape}")

        B, S, D = hidden_states.shape[0], hidden_states.shape[1], hidden_states.shape[2]

        # Log execution path
        logger.info(
            f"Qwen3VLGQAAttention.forward: B={B}, S={S}, D={D}, use_flash_attn={self.use_flash_attn}"
        )

        # QKV projections
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # Reshape to [B, S, num_heads, head_dim]
        q = q.reshape([B, S, self.num_heads, self.head_dim])
        k = k.reshape([B, S, self.num_kv_heads, self.head_dim])
        v = v.reshape([B, S, self.num_kv_heads, self.head_dim])

        # Apply Interleaved MRoPE
        q, k = self.rotary_emb(q, k, position_ids, position_type, grid_thw)

        # QK-Norm
        q = self.q_norm(q)
        k = self.k_norm(k)

        # KV Cache
        if use_cache and past_key_value is not None:
            k_cache, v_cache = past_key_value

            # Store in cache
            start_indices = [0, cache_position, 0, 0]
            k_cache.set_slice(k, start_indices)
            v_cache.set_slice(v, start_indices)

            # Retrieve full cache
            valid_len = cache_position + S
            k = k_cache.slice([0, 0, 0, 0], [B, valid_len, self.num_kv_heads, self.head_dim])
            v = v_cache.slice([0, 0, 0, 0], [B, valid_len, self.num_kv_heads, self.head_dim])

        present_key_value = past_key_value if use_cache else None

        # Repeat KV for GQA
        if self.group_size > 1:
            k = self._repeat_kv(k, self.group_size)
            v = self._repeat_kv(v, self.group_size)

        # Transpose for SDPA: [B, S, H, D] -> [B, H, S, D]
        actual_seq_len = k.shape[1]
        q = q.reshape([B, self.num_heads, q.shape[1], self.head_dim])
        k = k.reshape([B, self.num_heads, actual_seq_len, self.head_dim])
        v = v.reshape([B, self.num_heads, actual_seq_len, self.head_dim])

        # Use Attention Tensor Direct if available (FAST!)
        if self.use_attention_tensor_direct and self._attention_lib is not None:
            attn_out = self._attention_tensor_direct(q, k, v, B, actual_seq_len)
        # Use Flash Attention V3 if available
        elif self.use_flash_attn:
            from inference_pio.plugins.common.flash_attention_custom import flash_attention

            attn_out = flash_attention(q, k, v, scale=self.scale, causal=0)
        else:
            # Use C++ small_matmul for attention
            attn_out = self._attention_with_small_matmul(q, k, v)

        # Reshape back to [B, S, hidden_size]
        attn_out = self._reshape_attention_output(attn_out, B, actual_seq_len)

        # Output projection
        output = self.o_proj(attn_out)

        return output, present_key_value

    def _attention_tensor_direct(
        self, q: Tensor, k: Tensor, v: Tensor, B: int, seq_len: int
    ) -> Tensor:
        """Use C++ Attention Tensor Direct optimization."""
        # Get data pointers from tensors
        q_ptr = q._handle.contents.data
        k_ptr = k._handle.contents.data
        v_ptr = v._handle.contents.data

        # Create output tensor
        attn_out = Tensor([B, self.num_heads, seq_len, self.head_dim])
        attn_out_ptr = attn_out._handle.contents.data

        # Call C++ attention
        self._attention_lib.attention_tensor_direct(
            q_ptr,
            k_ptr,
            v_ptr,
            attn_out_ptr,
            self.num_heads,
            seq_len,
            self.head_dim,
            ctypes.c_float(self.scale),
        )

        logger.debug("Used Attention Tensor Direct (C++)")
        return attn_out

    def _attention_with_small_matmul(
        self, q: Tensor, k: Tensor, v: Tensor, scale: Optional[float] = None
    ) -> Tensor:
        """
        Attention with C++ small_matmul optimization.

        Uses C++ small_matmul for attention score computation.

        Args:
            q: Query [B, H, S_q, D]
            k: Key [B, H, S_k, D]
            v: Value [B, H, S_k, D]
            scale: Optional scale factor (default: 1/sqrt(D))

        Returns:
            Attention output [B, H, S_q, D]
        """
        from inference_pio.models.qwen3_vl_2b.ops import small_matmul

        # Get dimensions
        B, H, S_q, D = q.shape[0], q.shape[1], q.shape[2], q.shape[3]
        S_k = k.shape[2]

        logger.debug(
            f"Using C++ small_matmul for attention: B={B}, H={H}, S_q={S_q}, S_k={S_k}, D={D}"
        )

        # Convert to lists for C++ processing
        q_list = q.to_list()
        k_list = k.to_list()
        v_list = v.to_list()

        # Use C++ attention scores with scale
        if scale is None:
            scale = self.scale

        # Compute attention: Q @ K.T @ V with scale
        scores = small_matmul.attention_scores(q_list, k_list, B, H, S_q, S_k, D, scale)

        # Softmax (optimized in cpp_tensor_ops)
        from inference_pio.plugins.cpu.cpp_tensor_ops_wrapper import cpp_tensor_ops

        probs = cpp_tensor_ops.softmax(scores)

        # Apply attention to values: probs @ V
        output_list = small_matmul.small_matmul(probs, v_list, B * H, S_q, S_k, D)

        # Create output tensor
        attn_out = Tensor([B, H, S_q, D])
        attn_out.load(output_list)

        logger.debug("C++ small_matmul attention completed")
        return attn_out

    def _reshape_attention_output(self, attn_out: Tensor, B: int, S: int) -> Tensor:
        """Reshape attention output from [B, H, S, D] to [B, S, H*D]."""
        attn_out_list = attn_out.to_list()

        # Flatten nested list structure
        def flatten(lst):
            result = []
            for item in lst:
                if isinstance(item, list):
                    result.extend(flatten(item))
                else:
                    result.append(item)
            return result

        attn_out_flat = flatten(attn_out_list)

        B_dim, H, S_attn, D = (
            attn_out.shape[0],
            attn_out.shape[1],
            attn_out.shape[2],
            attn_out.shape[3],
        )

        # Transpose from [B, H, S, D] to [B, S, H, D]
        transposed = []
        for b in range(B_dim):
            for s in range(S_attn):
                for h in range(H):
                    for d in range(D):
                        idx = ((b * H + h) * S_attn + s) * D + d
                        transposed.append(attn_out_flat[idx])

        # Reshape to [B, S, H*D]
        result = Tensor([B, S, H * D])
        result.load(transposed)

        return result


__all__ = ["Qwen3VLGQAAttention"]
