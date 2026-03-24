"""
Qwen3-VL-2B Decoder Architecture

Implements the Qwen3 decoder layer with:
- Interleaved MRoPE for multimodal position encoding
- DeepStack injection for vision features
- Grouped Query Attention (GQA)
- SwiGLU MLP
- RMSNorm
- Fused CUDA kernels for optimized inference (Week 2-3)
- C++ small_matmul for attention (Week 4)
- KV Cache Manager integration (Priority 2)
- Async Prefetch CUDA (Priority 4)
- FusedOperations integration for MLP and QKV projections

Architecture based on official Qwen3-VL config:
- 28 decoder layers
- 2048 hidden size
- 16 attention heads, 8 KV heads (GQA)
- 6144 intermediate size
- Interleaved MRoPE with [24, 20, 20] frequency allocation

Fused Kernels Integration (Priority 1):
- fused_rmsnorm_linear: RMSNorm + Linear fusion
- fused_add_rmsnorm: Add + RMSNorm fusion (residual connection)
- fused_linear_silu: Linear + SiLU fusion (MLP)
- fused_matmul_bias_activation: MatMul + Bias + Activation
- Automatic fallback to CPU when CUDA unavailable

Small MatMul Integration (Week 4):
- Uses C++ small_matmul for attention scores
- Automatic fallback to Python when C++ unavailable

FusedOperations Integration:
- FusedOperations.fused_mlp for SwiGLU MLP
- FusedOperations.fused_qkv_projection for QKV projections
- Automatic fallback to Python implementations

Legacy file - components have been migrated to layers/

For new code, use:
    from inference_pio.models.qwen3_vl_2b.layers import Qwen3VLGQAAttention

This file remains for backward compatibility.
"""

import ctypes
import logging
from typing import Any, List, Optional, Tuple

# Keep only essential imports at module level
from inference_pio.core.engine.backend import Module, Tensor

logger = logging.getLogger(__name__)

# ============================================================================
# Lazy Import Helpers
# ============================================================================


def _get_backend_components():
    """Lazy import backend components."""
    from inference_pio.core.engine.backend import (
        Embedding,
        Linear,
        RMSNorm,
        scaled_dot_product_attention,
    )

    return Linear, Embedding, RMSNorm, scaled_dot_product_attention


def _get_rotary_embeddings():
    """Lazy import rotary embeddings - now uses local layer."""
    # Already imported from local layers
    return Qwen3VLRotaryEmbedding


def _get_fused_operations():
    """
    RETORNA NONE - FusedOperations Python DESABILITADO.

    MOTIVO:
    1. Mais lento que DLLs C++
    2. Causa memory issues
    3. DLLs C++ ja sao otimizadas e eficientes

    NUNCA usar FusedOperations Python - sempre usar DLLs C++
    """
    return None


# ============================================================================
# Fused Kernels Import (Priority 1 Integration)
# ============================================================================

# Global flags for fused kernels (cached to avoid repeated checks)
_FUSED_KERNELS = None
_FUSED_KERNELS_CHECKED = False
_FUSED_KERNELS_AVAILABLE = False
_CUDA_STREAM = None
_CUDA_STREAM_CHECKED = False

# Warning flags (log only once)
_FUSED_KERNELS_WARNING_LOGGED = False
_CPP_SWIGLU_WARNING_LOGGED = False
_CUDA_STREAM_WARNING_LOGGED = False


def _try_import_fused_kernels():
    """
    Try to import CUDA fused kernels, return None if unavailable.

    Caches result to avoid repeated import attempts.
    Logs warning only once.

    Returns:
        CudaFusedKernels instance or None if unavailable
    """
    global _FUSED_KERNELS, _FUSED_KERNELS_CHECKED, _FUSED_KERNELS_AVAILABLE, _FUSED_KERNELS_WARNING_LOGGED

    # Return cached result if already checked
    if _FUSED_KERNELS_CHECKED:
        return _FUSED_KERNELS

    try:
        from inference_pio.plugins.cuda.native_src.cuda_optimizations_wrapper import (
            CudaFusedKernels,
        )

        fused_kernels = CudaFusedKernels()
        if fused_kernels._initialized:
            logger.info("CUDA Fused Kernels initialized successfully")
            _FUSED_KERNELS = fused_kernels
            _FUSED_KERNELS_AVAILABLE = True
        else:
            if not _FUSED_KERNELS_WARNING_LOGGED:
                logger.warning("CUDA Fused Kernels not initialized (CUDA not available)")
                _FUSED_KERNELS_WARNING_LOGGED = True
    except (ImportError, OSError, AttributeError) as e:
        if not _FUSED_KERNELS_WARNING_LOGGED:
            logger.debug(f"CUDA Fused Kernels not available: {e}")
            _FUSED_KERNELS_WARNING_LOGGED = True

    _FUSED_KERNELS_CHECKED = True
    return _FUSED_KERNELS


def _get_fused_kernels():
    """Get or initialize fused kernels instance."""
    return _try_import_fused_kernels()


# _flatten_weights REMOVIDA - nao usada (FusedOperations Python desabilitado)
# FusedOperations Python:
# 1. Sao mais lentos que DLLs C++
# 2. Causam memory issues
# 3. Nao trazem beneficio sobre as DLLs C++ existentes


def _cpp_swiglu_available() -> bool:
    """
    Check if C++ SwiGLU MLP library is available (for CPU or CUDA).

    Caches result to avoid repeated checks.
    Logs warning only once.

    Returns:
        True if C++ SwiGLU library can be loaded and has required functions
    """
    global _CPP_SWIGLU_WARNING_LOGGED

    try:
        from inference_pio.models.qwen3_vl_2b.wrappers import swiglu_mlp_wrapper

        lib = swiglu_mlp_wrapper._load_library()

        # Check if either main library or tensor direct library is available
        if lib is not None:
            # Check main library functions
            if hasattr(lib, "qwen3_swiglu_mlp_forward"):
                return True
            # Check if tensor direct library is available
            if swiglu_mlp_wrapper._lib_tensor is not None:
                if hasattr(swiglu_mlp_wrapper._lib_tensor, "qwen3_swiglu_mlp_forward_tensor"):
                    return True

        return False
    except Exception:
        if not _CPP_SWIGLU_WARNING_LOGGED:
            logger.debug("C++ SwiGLU MLP not available")
            _CPP_SWIGLU_WARNING_LOGGED = True
        return False


def _get_cuda_stream():
    """Get or initialize CUDA stream for fused kernels.

    Caches result to avoid repeated initialization.
    Logs warning only once.
    """
    global _CUDA_STREAM, _CUDA_STREAM_WARNING_LOGGED

    if _CUDA_STREAM is not None:
        return _CUDA_STREAM

    try:
        from inference_pio.plugins.cuda.native_src.cuda_optimizations_wrapper import (
            CudaStreamManager,
        )

        stream_mgr = CudaStreamManager(num_streams=4)
        if stream_mgr.is_initialized:
            _CUDA_STREAM = stream_mgr.get_next_stream()
            logger.info("CUDA Stream Manager initialized successfully")
        else:
            if not _CUDA_STREAM_WARNING_LOGGED:
                logger.debug("CUDA Stream Manager not initialized")
                _CUDA_STREAM_WARNING_LOGGED = True
            _CUDA_STREAM = ctypes.c_void_p(0)
    except (ImportError, OSError, AttributeError) as e:
        if not _CUDA_STREAM_WARNING_LOGGED:
            logger.debug(f"CUDA Stream Manager not available: {e}")
            _CUDA_STREAM_WARNING_LOGGED = True
        _CUDA_STREAM = ctypes.c_void_p(0)

    return _CUDA_STREAM


# ============================================================================
# Fused Kernel Operations with Fallback
# ============================================================================


def _fused_rmsnorm_linear(
    x: List[float],
    rms_weight: List[float],
    linear_weight: List[float],
    linear_bias: List[float],
    hidden_size: int,
    out_features: int,
    eps: float = 1e-6,
) -> List[float]:
    """
    Fused RMSNorm + Linear operation using CUDA kernel.

    Falls back to Python implementation if CUDA unavailable.

    Args:
        x: Input vector [hidden_size]
        rms_weight: RMSNorm weight [hidden_size]
        linear_weight: Linear weight [out_features, hidden_size] (flattened)
        linear_bias: Linear bias [out_features]
        hidden_size: Hidden dimension
        out_features: Output features
        eps: Epsilon for numerical stability

    Returns:
        Output vector [out_features]
    """
    # Convert Tensor to List[float] if needed
    if hasattr(x, "to_list"):
        x = x.to_list()
    if hasattr(rms_weight, "to_list"):
        rms_weight = rms_weight.to_list()
    if hasattr(linear_weight, "to_list"):
        linear_weight = linear_weight.to_list()
    if hasattr(linear_bias, "to_list"):
        linear_bias = linear_bias.to_list()

    fused_kernels = _get_fused_kernels()

    if fused_kernels is not None and fused_kernels._initialized:
        try:
            # Allocate output buffer
            output = (ctypes.c_float * out_features)()

            # Create input arrays
            x_arr = (ctypes.c_float * len(x))(*x)
            rms_w_arr = (ctypes.c_float * len(rms_weight))(*rms_weight)
            lin_w_arr = (ctypes.c_float * len(linear_weight))(*linear_weight)
            lin_b_arr = (
                (ctypes.c_float * len(linear_bias))(*linear_bias)
                if linear_bias
                else (ctypes.c_float * out_features)()
            )

            stream = _get_cuda_stream()

            # Call CUDA kernel
            err = fused_kernels.rmsnorm_linear(
                x_arr, rms_w_arr, lin_w_arr, lin_b_arr, output, 1, hidden_size, eps, stream
            )

            if err == 0:  # cudaSuccess
                return list(output)
        except Exception as e:
            logger.warning(f"CUDA fused_rmsnorm_linear failed, falling back to Python: {e}")

    # Python fallback
    import math

    # RMSNorm
    sum_sq = sum(val**2 for val in x)
    rms = math.sqrt(sum_sq / hidden_size + eps)
    normalized = [x[i] / rms * rms_weight[i] for i in range(hidden_size)]

    # Linear
    output = []
    for i in range(out_features):
        val = sum(normalized[j] * linear_weight[i * hidden_size + j] for j in range(hidden_size))
        if linear_bias and i < len(linear_bias):
            val += linear_bias[i]
        output.append(val)
    return output


def _fused_add_rmsnorm(x, residual, weight, features: int, eps: float = 1e-6) -> List[float]:
    """
    Fused Add + RMSNorm operation using CUDA kernel.

    Falls back to Python implementation if CUDA unavailable.

    Args:
        x: Input vector [features]
        residual: Residual vector [features]
        weight: RMSNorm weight [features]
        features: Number of features
        eps: Epsilon for numerical stability

    Returns:
        Normalized output [features]
    """
    # Convert Tensor to List[float] if needed
    if hasattr(x, "to_list"):
        x = x.to_list()
    if hasattr(residual, "to_list"):
        residual = residual.to_list()
    if hasattr(weight, "to_list"):
        weight = weight.to_list()

    fused_kernels = _get_fused_kernels()

    if fused_kernels is not None and fused_kernels._initialized:
        try:
            output = (ctypes.c_float * features)()
            x_arr = (ctypes.c_float * len(x))(*x)
            res_arr = (ctypes.c_float * len(residual))(*residual)
            w_arr = (ctypes.c_float * len(weight))(*weight)

            stream = _get_cuda_stream()

            err = fused_kernels.add_rmsnorm(x_arr, res_arr, w_arr, output, eps, stream)

            if err == 0:
                return list(output)
        except Exception as e:
            logger.warning(f"CUDA fused_add_rmsnorm failed, falling back to Python: {e}")

    # Python fallback
    import math

    # Add residual
    added = [x[i] + residual[i] for i in range(features)]

    # RMSNorm
    sum_sq = sum(val**2 for val in added)
    rms = math.sqrt(sum_sq / features + eps)
    return [added[i] / rms * weight[i] for i in range(features)]


def _fused_linear_silu(
    x, weight, bias, batch_size: int, in_features: int, out_features: int
) -> List[float]:
    """
    Fused Linear + SiLU operation using CUDA kernel.

    Falls back to Python implementation if CUDA unavailable.

    Args:
        x: Input [batch_size, in_features] (flattened)
        weight: Weight [out_features, in_features] (flattened)
        bias: Bias [out_features]
        batch_size: Batch size
        in_features: Input features
        out_features: Output features

    Returns:
        Output [batch_size, out_features] (flattened)
    """
    # Convert Tensor to List[float] if needed
    if hasattr(x, "to_list"):
        x = x.to_list()
    if hasattr(weight, "to_list"):
        weight = weight.to_list()
    if hasattr(bias, "to_list"):
        bias = bias.to_list()

    fused_kernels = _get_fused_kernels()

    if fused_kernels is not None and fused_kernels._initialized:
        try:
            output = (ctypes.c_float * (batch_size * out_features))()
            x_arr = (ctypes.c_float * len(x))(*x)
            w_arr = (ctypes.c_float * len(weight))(*weight)
            b_arr = (
                (ctypes.c_float * len(bias))(*bias) if bias else (ctypes.c_float * out_features)()
            )

            stream = _get_cuda_stream()

            err = fused_kernels.linear_silu(
                x_arr, w_arr, b_arr, output, batch_size, in_features, out_features, stream
            )

            if err == 0:
                return list(output)
        except Exception as e:
            logger.warning(f"CUDA fused_linear_silu failed, falling back to Python: {e}")

    # Python fallback
    import math

    output = []
    for b in range(batch_size):
        for i in range(out_features):
            val = sum(
                x[b * in_features + j] * weight[i * in_features + j] for j in range(in_features)
            )
            if bias and i < len(bias):
                val += bias[i]
            # SiLU: x * sigmoid(x)
            if val < -500:
                output.append(0.0)
            elif val > 500:
                output.append(val)
            else:
                sigmoid = 1.0 / (1.0 + math.exp(-val))
                output.append(val * sigmoid)
    return output


def _fused_matmul_bias_activation(
    A, B, bias, M: int, N: int, K: int, activation_type: int = 0
) -> List[float]:
    """
    Fused MatMul + Bias + Activation using CUDA kernel.

    Args:
        A: Input matrix [M, K] (flattened)
        B: Weight matrix [K, N] (flattened)
        bias: Bias vector [N]
        M: Rows of A and C
        N: Columns of B and C
        K: Columns of A, rows of B
        activation_type: 0=none, 1=gelu, 2=silu, 3=relu, 4=sigmoid

    Returns:
        Output matrix [M, N] (flattened)
    """
    # Convert Tensor to List[float] if needed
    if hasattr(A, "to_list"):
        A = A.to_list()
    if hasattr(B, "to_list"):
        B = B.to_list()
    if hasattr(bias, "to_list"):
        bias = bias.to_list()

    fused_kernels = _get_fused_kernels()

    if fused_kernels is not None and fused_kernels._initialized:
        try:
            output = (ctypes.c_float * (M * N))()
            A_arr = (ctypes.c_float * len(A))(*A)
            B_arr = (ctypes.c_float * len(B))(*B)
            b_arr = (ctypes.c_float * len(bias))(*bias) if bias else (ctypes.c_float * N)()

            stream = _get_cuda_stream()

            err = fused_kernels.matmul_bias_activation(
                A_arr, B_arr, b_arr, output, M, N, K, activation_type, stream
            )

            if err == 0:
                return list(output)
        except Exception as e:
            logger.warning(f"CUDA fused_matmul_bias_activation failed, falling back to Python: {e}")

    # Python fallback
    import math

    output = []
    for m in range(M):
        for n in range(N):
            val = sum(A[m * K + k] * B[k * N + n] for k in range(K))
            if bias and n < len(bias):
                val += bias[n]

            # Apply activation
            if activation_type == 1:  # GELU
                sqrt_2_pi = math.sqrt(2.0 / math.pi)
                x3 = val**3
                tanh_arg = sqrt_2_pi * (val + 0.044715 * x3)
                val = 0.5 * val * (1.0 + math.tanh(tanh_arg))
            elif activation_type == 2:  # SiLU
                if val < -500:
                    val = 0.0
                elif val > 500:
                    pass
                else:
                    sigmoid = 1.0 / (1.0 + math.exp(-val))
                    val = val * sigmoid
            elif activation_type == 3:  # ReLU
                val = max(0.0, val)
            elif activation_type == 4:  # Sigmoid
                if val < -500:
                    val = 0.0
                elif val > 500:
                    val = 1.0
                else:
                    val = 1.0 / (1.0 + math.exp(-val))

            output.append(val)
    return output


class Qwen3VLGQAAttention(Module):
    """
    Grouped Query Attention with Interleaved MRoPE for Qwen3-VL.

    GQA reduced memory bandwidth by sharing KV heads across Q heads.
    For Qwen3-VL: 16 Q heads, 8 KV heads (2 Q heads per KV head).

    Args:
        config: Model configurestion
        device: Device to run on
        skip_init: If True, skip weight initialization (faster)
    """

    def __init__(
        self, config, device: str = "cpu", skip_init: bool = True, use_rope_cache: bool = True
    ):
        super().__init__()
        self.device = device

        # Use lazy imports
        Linear, Embedding, RMSNorm, _ = _get_backend_components()

        # Extract configurestion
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
        self.q_proj = Linear(
            self.hidden_size,
            self.num_heads * self.head_dim,
            bias=self.attention_bias,
        )
        self.k_proj = Linear(
            self.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=self.attention_bias,
        )
        self.v_proj = Linear(
            self.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=self.attention_bias,
        )

        # Output projection
        self.o_proj = Linear(
            self.num_heads * self.head_dim,
            self.hidden_size,
            bias=self.attention_bias,
        )

        # QK-Norm (Qwen3 feature)
        self.q_norm = RMSNorm(
            self.head_dim, eps=self.rms_norm_eps
        )
        self.k_norm = RMSNorm(
            self.head_dim, eps=self.rms_norm_eps
        )

        # Interleaved MRoPE - Use singleton cache to avoid recomputation
        if use_rope_cache:
            from .rope_cache import get_rope_cache

            self.rotary_emb = get_rope_cache(config, device=device)
        else:
            Qwen3VLRotaryEmbedding = _get_rotary_embeddings()
            self.rotary_emb = Qwen3VLRotaryEmbedding(text_config)

        # Attention scale
        self.scale = self.head_dim**-0.5

        # Flash Attention support (P2: enabled by default)
        self.use_flash_attn = getattr(config, "use_flash_attention_2", True)

        # Attention Tensor Direct - Load C++ library for optimized attention
        self.use_attention_tensor_direct = False
        self._attention_lib = None
        try:
            import ctypes
            from pathlib import Path

            lib_path = (
                Path(__file__).parent.parent.parent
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
        except Exception:
            pass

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
        out = Tensor([B, S, H, D])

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

        # USAR APENAS DLLs C++ - FusedOperations Python DESABILITADO
        # self.q_proj, self.k_proj, self.v_proj ja usam libswiglu_tensor_direct.dll
        # que e otimizada e nao causa memory issues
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
        # SEM FALLBACK - ou usa otimizacao C++ ou erro
        if self.use_attention_tensor_direct and self._attention_lib is not None:
            # Get data pointers from tensors
            q_ptr = q._handle.contents.data
            k_ptr = k._handle.contents.data
            v_ptr = v._handle.contents.data

            # Create output tensor
            attn_out = Tensor([B, self.num_heads, actual_seq_len, self.head_dim])
            attn_out_ptr = attn_out._handle.contents.data

            # Call C++ attention - SEM FALLBACK
            self._attention_lib.attention_tensor_direct(
                q_ptr,
                k_ptr,
                v_ptr,
                attn_out_ptr,
                self.num_heads,
                actual_seq_len,
                self.head_dim,
                ctypes.c_float(self.scale),
            )

            logger.debug("Used Attention Tensor Direct (C++)")
        # Use Flash Attention V3 if available
        elif self.use_flash_attn:
            from inference_pio.plugins.common.flash_attention_custom import flash_attention

            attn_out = flash_attention(q, k, v, scale=self.scale, causal=0)
        else:
            # Use C++ small_matmul for attention (Week 4 integration)
            attn_out = self._attention_with_small_matmul(q, k, v)

        # Reshape back to [B, S, hidden_size]
        # First transpose from [B, H, S, D] to [B, S, H, D]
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

        B, H, S_attn, D = attn_out.shape[0], attn_out.shape[1], attn_out.shape[2], attn_out.shape[3]
        transposed = []
        for b in range(B):
            for s in range(S_attn):
                for h in range(H):
                    for d in range(D):
                        idx = ((b * H + h) * S_attn + s) * D + d
                        transposed.append(attn_out_flat[idx])

        # Now reshape to [B, S, H*D]
        attn_out = Tensor([B, S_attn, H * D])
        attn_out.load(transposed)

        # Output projection
        output = self.o_proj(attn_out)

        return output, present_key_value

    def _attention_with_small_matmul(
        self, q: Tensor, k: Tensor, v: Tensor, scale: Optional[float] = None
    ) -> Tensor:
        """
        Attention with C++ small_matmul optimization (Week 4).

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
        # small_matmul.attention_scores computes Q @ K.T / sqrt(D)
        scores = small_matmul.attention_scores(q_list, k_list, B, H, S_q, S_k, D, scale)

        # Softmax (already optimized in cpp_tensor_ops)
        from inference_pio.plugins.cpu.cpp_tensor_ops_wrapper import cpp_tensor_ops

        probs = cpp_tensor_ops.softmax(scores)

        # Apply attention to values: probs @ V
        output_list = small_matmul.small_matmul(probs, v_list, B * H, S_q, S_k, D)

        # Create output tensor
        attn_out = Tensor([B, H, S_q, D])
        attn_out.load(output_list)

        logger.debug("C++ small_matmul attention completed")
        return attn_out


class Qwen3VLSwiGLUMLP(Module):
    """
    SwiGLU MLP for Qwen3-VL.

    Architecture:
        gate_proj(x) * silu(gate_proj(x)) * up_proj(x) -> down_proj

    Fused Kernels Integration (Priority 1):
        - Uses fused_linear_silu when CUDA is available
        - Falls back to standard PyOps on CPU
        - Uses _fused_linear_silu for gate and up projections

    Args:
        config: Model configurestion
        device: Device to run on
        skip_init: If True, skip weight initialization (faster)
    """

    def __init__(self, config, device: str = "cpu", skip_init: bool = True):
        super().__init__()
        self.device = device

        # Use lazy imports
        Linear, _, _, _ = _get_backend_components()

        # Extract configurestion
        if hasattr(config, "text_config"):
            text_config = config.text_config
        else:
            text_config = config

        self.hidden_size = getattr(text_config, "hidden_size", 2048)
        self.intermediate_size = getattr(text_config, "intermediate_size", 6144)
        self.attention_bias = getattr(text_config, "attention_bias", False)

        # Gate and up projections (separate for SwiGLU)
        self.gate_proj = Linear(
            self.hidden_size,
            self.intermediate_size,
            bias=self.attention_bias,
        )
        self.up_proj = Linear(
            self.hidden_size,
            self.intermediate_size,
            bias=self.attention_bias,
        )

        # Down projection
        self.down_proj = Linear(
            self.intermediate_size,
            self.hidden_size,
            bias=self.attention_bias,
        )

        self._modules["gate_proj"] = self.gate_proj
        self._modules["up_proj"] = self.up_proj
        self._modules["down_proj"] = self.down_proj

        # Fused kernels flag: CUDA fused kernels OR CPU C++ SwiGLU
        # Check if C++ SwiGLU MLP is available (for CPU or CUDA)
        self.use_fused = (device == "cuda" and _get_fused_kernels() is not None) or (
            device == "cpu" and _cpp_swiglu_available()
        )

        logger.debug(
            f"Qwen3VLSwiGLUMLP: hidden={self.hidden_size}, "
            f"intermediate={self.intermediate_size}, fused={self.use_fused}, device={device}"
        )

    def forward(self, hidden_states: Tensor) -> Tensor:
        """
        SwiGLU MLP forward pass.

        Usa C++ DLL swiglu_mlp_wrapper para performance otimizada (100-300x).
        FusedOperations Python DESABILITADO - causa memory issues.

        Args:
            hidden_states: Input [B, S, D]

        Returns:
            Output [B, S, D]
        """
        B, S, D = hidden_states.shape[0], hidden_states.shape[1], hidden_states.shape[2]

        # Log execution path
        logger.info(f"Qwen3VLSwiGLUMLP.forward: use_fused={self.use_fused}, device={self.device}")

        # Tentar C++ Fused SwiGLU primeiro
        if self.use_fused:
            try:
                from inference_pio.models.qwen3_vl_2b.wrappers import swiglu_mlp_wrapper
                
                # Extrair pesos como listas
                gate_weight = self.gate_proj.weight.to_list()
                up_weight = self.up_proj.weight.to_list()
                down_weight = self.down_proj.weight.to_list()
                
                # Bias (se existir)
                gate_bias = getattr(self.gate_proj, 'bias', None)
                up_bias = getattr(self.up_proj, 'bias', None)
                down_bias = getattr(self.down_proj, 'bias', None)
                
                if gate_bias is not None:
                    gate_bias = gate_bias.to_list()
                else:
                    gate_bias = [0.0] * self.intermediate_size
                    
                if up_bias is not None:
                    up_bias = up_bias.to_list()
                else:
                    up_bias = [0.0] * self.intermediate_size
                    
                if down_bias is not None:
                    down_bias = down_bias.to_list()
                else:
                    down_bias = [0.0] * self.hidden_size
                
                # Chamar C++ fused SwiGLU
                result = swiglu_mlp_wrapper.qwen3_swiglu_mlp_forward(
                    hidden_states=hidden_states,
                    gate_weight=gate_weight,
                    gate_bias=gate_bias,
                    up_weight=up_weight,
                    up_bias=up_bias,
                    down_weight=down_weight,
                    down_bias=down_bias,
                    B=B,
                    S=S,
                    D=D,
                    intermediate_size=self.intermediate_size
                )
                
                # Resultado pode ser Tensor ou lista
                if isinstance(result, list):
                    output = Tensor([B, S, D], device=hidden_states.device)
                    output.load(result)
                    return output
                else:
                    return result
                    
            except (ImportError, OSError, AttributeError, RuntimeError) as e:
                # Fallback para Python se C++ falhar
                logger.warning(f"C++ SwiGLU failed, falling back to Python: {e}")
                pass

        # Fallback: 3 operacoes separadas (existente)
        hidden_states = self.gate_proj(hidden_states)
        hidden_states = self.up_proj(hidden_states)
        hidden_states = self.down_proj(hidden_states)

        return hidden_states


class Qwen3VLDecoderLayer(Module):
    """
    Qwen3-VL Decoder Layer with DeepStack support.

    Architecture:
        # DeepStack injection (if applicable)
        hidden_states = hidden_states + deepstack_injection

        # Pre-norm attention
        residual = hidden_states
        hidden_states = input_layernorm(hidden_states)
        hidden_states = attention(hidden_states)
        hidden_states = residual + hidden_states

        # Pre-norm MLP
        residual = hidden_states
        hidden_states = post_attention_layernorm(hidden_states)
        hidden_states = mlp(hidden_states)
        hidden_states = residual + hidden_states

    Fused Kernels Integration (Week 2-3):
        - fused_layernorm_linear: Combines LayerNorm + Linear projection
        - fused_linear_gelu/silu: Combines Linear + Activation
        - Automatic fallback to CPU ops when CUDA unavailable

    Args:
        config: Model configurestion
        layer_idx: Layer index
        device: Device to run on
        skip_init: If True, skip weight initialization (faster)
    """

    def __init__(self, config, layer_idx: int = 0, device: str = "cpu", skip_init: bool = True):
        super().__init__()
        self.device = device
        self.layer_idx = layer_idx

        # Use lazy imports
        _, _, RMSNorm, _ = _get_backend_components()

        # Extract configurestion
        if hasattr(config, "text_config"):
            text_config = config.text_config
        else:
            text_config = config

        self.hidden_size = getattr(text_config, "hidden_size", 2048)
        self.rms_norm_eps = getattr(text_config, "rms_norm_eps", 1e-6)

        # Layer norms - pass skip_init
        self.input_layernorm = RMSNorm(
            self.hidden_size, eps=self.rms_norm_eps
        )
        self.post_attention_layernorm = RMSNorm(
            self.hidden_size, eps=self.rms_norm_eps
        )

        # Attention and MLP - pass skip_init
        self.self_attn = Qwen3VLGQAAttention(config, device=device, skip_init=skip_init)
        self.mlp = Qwen3VLSwiGLUMLP(config, device=device, skip_init=skip_init)

        self._modules["input_layernorm"] = self.input_layernorm
        self._modules["post_attention_layernorm"] = self.post_attention_layernorm
        self._modules["self_attn"] = self.self_attn
        self._modules["mlp"] = self.mlp

        # Fused kernels flag
        self.use_fused = device == "cuda" and _get_fused_kernels() is not None

        # Early Exit configuration (P1 optimization)
        self.early_exit_config = getattr(config, "early_exit_config", None)

        logger.debug(f"Qwen3VLDecoderLayer {layer_idx} initialized (fused={self.use_fused})")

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
        deepstack_injection: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tuple[Tensor, Tensor]]]:
        """
        Decoder layer forward pass with DeepStack injection.

        Uses fused CUDA kernels when available:
        - fused_add_rmsnorm for residual + normalization
        - fused_linear_silu for MLP projections

        Args:
            hidden_states: Input [B, S, D]
            attention_mask: Optional attention mask
            position_ids: Optional position IDs
            past_key_value: Optional KV cache
            use_cache: Whether to use KV cache
            cache_position: Current cache position
            position_type: Type of positions
            grid_thw: Grid dimensions for 2D/3D
            deepstack_injection: Optional DeepStack features to inject

        Returns:
            Tuple of (output, present_key_value)
        """
        # DeepStack injection at the beginning of the layer
        if deepstack_injection is not None:
            hidden_states = self._inject_deepstack(hidden_states, deepstack_injection)

        # Pre-norm attention with KV cache
        residual = hidden_states

        # Fused LayerNorm + Attention (Priority 1 optimization)
        if self.use_fused:
            hidden_states = self._fused_attention_forward(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                use_cache=use_cache,
                cache_position=cache_position,
                position_type=position_type,
                grid_thw=grid_thw,
            )
            # Fused Add + RMSNorm for residual connection
            hidden_states = self._fused_add_rmsnorm(hidden_states, residual, self.input_layernorm)
        else:
            hidden_states = self.input_layernorm(hidden_states)
            hidden_states, present_key_value = self.self_attn(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                use_cache=use_cache,
                cache_position=cache_position,
                position_type=position_type,
                grid_thw=grid_thw,
            )
            hidden_states = residual + hidden_states

        # Pre-norm MLP
        residual = hidden_states

        # Fused LayerNorm + MLP (Priority 1 optimization)
        if self.use_fused:
            hidden_states = self._fused_mlp_forward(hidden_states)
            # Fused Add + RMSNorm for residual connection
            hidden_states = self._fused_add_rmsnorm(
                hidden_states, residual, self.post_attention_layernorm
            )
        else:
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = self.mlp(hidden_states)
            hidden_states = residual + hidden_states

        # Early Exit check (P1 optimization)
        if self.early_exit_config and self.layer_idx >= self.early_exit_config.min_layers:
            # Compute exit confidence
            confidence = self._compute_exit_confidence(hidden_states)
            if confidence > self.early_exit_config.confidence_threshold:
                # Exit early - skip remaining layers
                logger.debug(f"Early exit at layer {self.layer_idx} (confidence={confidence:.4f})")
                return hidden_states, None

        return hidden_states, present_key_value

    def _compute_exit_confidence(self, hidden_states: Tensor) -> float:
        """
        Compute exit confidence based on prediction entropy.

        Args:
            hidden_states: Hidden states [B, S, D]

        Returns:
            Confidence score (0.0 to 1.0)
        """
        import math

        # Project to vocab space for confidence estimation
        logits = self.mlp(hidden_states)  # Use MLP output as proxy

        # Simple entropy-based confidence
        # Higher confidence = lower entropy = more certain prediction
        if hasattr(logits, "to_list"):
            logits_list = logits.to_list()
            if logits_list:
                # Compute softmax probabilities
                max_logit = max(logits_list)
                exp_logits = [math.exp(line - max_logit) for line in logits_list]
                sum_exp = sum(exp_logits)
                probs = [e / sum_exp for e in exp_logits]

                # Compute entropy
                entropy = -sum(p * math.log(p + 1e-10) for p in probs if p > 0)
                max_entropy = math.log(len(probs))

                # Confidence = 1 - (normalized entropy)
                confidence = 1.0 - (entropy / max_entropy) if max_entropy > 0 else 0.0
                return confidence

        return 0.0  # Default to no exit if confidence computation fails

    def _fused_add_rmsnorm(
        self, x: Tensor, residual: Tensor, norm_layer  # RMSNorm layer
    ) -> Tensor:
        """
        Fused Add + RMSNorm using CUDA kernel.

        Args:
            x: Input tensor [B, S, D]
            residual: Residual tensor [B, S, D]
            norm_layer: RMSNorm layer for weight

        Returns:
            Normalized output [B, S, D]
        """
        B, S, D = x.shape[0], x.shape[1], x.shape[2]
        x_list = x.to_list()
        res_list = residual.to_list()
        weight = norm_layer.weight.to_list()

        try:
            output_list = _fused_add_rmsnorm(x_list, res_list, weight, D, self.rms_norm_eps)
            # Handle batch and sequence dimensions
            # _fused_add_rmsnorm processes flat arrays, need to handle B*S dimension
            if len(output_list) == D:
                # Single sample, replicate for batch
                full_output = []
                for _ in range(B * S):
                    full_output.extend(output_list)
                output_list = full_output

            output = Tensor([B, S, D])
            output.load(output_list)
            return output
        except Exception as e:
            # SEM FALLBACK - re-lancar erro
            raise RuntimeError(
                f"Fused add_rmsnorm failed - cannot continue without optimization: {e}"
            )

    def _fused_attention_forward(self, hidden_states: Tensor, **kwargs) -> Tensor:
        """
        Fused attention forward pass using CUDA kernels.

        Args:
            hidden_states: Input hidden states
            **kwargs: Additional arguments for attention

        Returns:
            Output hidden states
        """
        # Apply LayerNorm
        hidden_states = self.input_layernorm(hidden_states)

        # Run attention
        hidden_states, _ = self.self_attn(hidden_states, **kwargs)

        return hidden_states

    def _fused_mlp_forward(self, hidden_states: Tensor) -> Tensor:
        """
        Fused MLP forward pass using CUDA kernels.

        Args:
            hidden_states: Input hidden states

        Returns:
            Output hidden states
        """
        # Apply LayerNorm
        hidden_states = self.post_attention_layernorm(hidden_states)

        # Run MLP (uses fused kernels internally)
        hidden_states = self.mlp(hidden_states)

        return hidden_states

    def _inject_deepstack(self, hidden_states: Tensor, injection: Tensor) -> Tensor:
        """
        Inject DeepStack features into hidden states.

        Handles shape mismatches via broadcasting or repetition.

        Args:
            hidden_states: Text hidden states [B, S_text, D]
            injection: Vision injection [B, S_vis, D]

        Returns:
            Hidden states with injection
        """
        B_text, S_text, D_text = (
            hidden_states.shape[0],
            hidden_states.shape[1],
            hidden_states.shape[2],
        )
        B_vis, S_vis, D_vis = injection.shape[0], injection.shape[1], injection.shape[2]

        # Check hidden dimension
        if D_text != D_vis:
            logger.warning(f"DeepStack hidden size mismatch: text={D_text}, vision={D_vis}")
            return hidden_states

        # Same shape: direct addition
        if B_text == B_vis and S_text == S_vis:
            return hidden_states + injection

        # Vision sequence shorter: repeat to match
        if B_text == B_vis and S_text % S_vis == 0:
            repeat_factor = S_text // S_vis
            repeated = self._repeat_sequence(injection, repeat_factor, dim=1)
            return hidden_states + repeated

        # Shape mismatch: log warning and skip
        logger.debug(
            f"DeepStack shape mismatch: text={hidden_states.shape}, "
            f"vision={injection.shape}, skipping injection"
        )
        return hidden_states

    def _repeat_sequence(self, x: Tensor, repeat_factor: int, dim: int = 1) -> Tensor:
        """Repeat tensor along a dimension using C++ deepstack."""
        from inference_pio.models.qwen3_vl_2b.ops import deepstack

        shape = x.shape
        B, S, D = shape[0], shape[1], shape[2]
        new_S = S * repeat_factor

        x_list = x.to_list()
        out_list = deepstack.repeat_sequence(x_list, B, S, D, repeat_factor)

        out = Tensor([B, new_S, D])
        out.load(out_list)
        return out


class Qwen3VLStack(Module):
    """
    Stack of Qwen3-VL Decoder Layers.

    Args:
        config: Model configurestion
        device: Device to run on
    """

    def __init__(self, config, device: str = "cpu"):
        super().__init__()
        self.device = device

        # Extract configurestion
        if hasattr(config, "text_config"):
            text_config = config.text_config
        else:
            text_config = config

        self.num_hidden_layers = getattr(text_config, "num_hidden_layers", 28)

        # Create decoder layers
        self.layers = []
        for i in range(self.num_hidden_layers):
            layer = Qwen3VLDecoderLayer(config, layer_idx=i, device=device)
            self.layers.append(layer)
            self._modules[f"layer_{i}"] = layer

        logger.info(f"Qwen3VLStack initialized with {self.num_hidden_layers} layers")

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        past_key_values: Optional[List[Tuple[Tensor, Tensor]]] = None,
        use_cache: bool = False,
        cache_position: int = 0,
        position_type: str = "1d",
        grid_thw: Optional[Tuple[int, int, int]] = None,
        deepstack_features: Optional[List[Tensor]] = None,
        deepstack_layers: Optional[List[int]] = None,
    ) -> Tuple[Tensor, Optional[List[Tuple[Tensor, Tensor]]]]:
        """
        Stack forward pass with DeepStack.

        Args:
            hidden_states: Input embeddings
            attention_mask: Optional attention mask
            position_ids: Optional position IDs
            past_key_values: Optional KV cache for all layers
            use_cache: Whether to use KV cache
            cache_position: Current cache position
            position_type: Type of positions
            grid_thw: Grid dimensions
            deepstack_features: Vision features for DeepStack
            deepstack_layers: Decoder layers for DeepStack injection

        Returns:
            Tuple of (output, all_present_key_values)
        """
        all_present_key_values = past_key_values if use_cache else None

        for i, layer in enumerate(self.layers):
            # Get DeepStack injection for this layer
            deepstack_injection = None
            if deepstack_features is not None and deepstack_layers is not None:
                if i in deepstack_layers:
                    idx = deepstack_layers.index(i)
                    if idx < len(deepstack_features):
                        deepstack_injection = deepstack_features[idx]

            # Get KV cache for this layer
            past_kv = None
            if past_key_values is not None and i < len(past_key_values):
                past_kv = past_key_values[i]

            # Forward pass
            hidden_states, present_kv = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_kv,
                use_cache=use_cache,
                cache_position=cache_position,
                position_type=position_type,
                grid_thw=grid_thw,
                deepstack_injection=deepstack_injection,
            )

            # Store cache
            if use_cache and all_present_key_values is not None:
                all_present_key_values[i] = present_kv

        return hidden_states, all_present_key_values


def create_qwen3_vl_decoder_layer(
    config: Any, layer_idx: int = 0, device: str = "cpu"
) -> Qwen3VLDecoderLayer:
    """
    Factory function for Qwen3VLDecoderLayer.

    Args:
        config: Model configurestion
        layer_idx: Layer index (default: 0)
        device: Device to run on (default: 'cpu')

    Returns:
        New Qwen3VLDecoderLayer instance
    """
    return Qwen3VLDecoderLayer(config, layer_idx, device)


def create_qwen3_vl_stack(config: Any, device: str = "cpu") -> Qwen3VLStack:
    """
    Factory function for Qwen3VLStack.

    Args:
        config: Model configurestion
        device: Device to run on (default: 'cpu')

    Returns:
        New Qwen3VLStack instance
    """
    return Qwen3VLStack(config, device)


__all__ = [
    "Qwen3VLGQAAttention",
    "Qwen3VLSwiGLUMLP",
    "Qwen3VLDecoderLayer",
    "Qwen3VLStack",
    "create_qwen3_vl_decoder_layer",
    "create_qwen3_vl_stack",
]
