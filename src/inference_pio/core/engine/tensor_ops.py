"""
Tensor Operations Interface (C Backend)

Com integração Flash Attention Pascal e precompute_freqs_cis CUDA.
"""

import math
import logging
from typing import Tuple, Optional

from .backend import Tensor

logger = logging.getLogger(__name__)

# ============================================================================
# IMPORTS OPCIONAIS PARA ACELERAÇÃO CUDA
# ============================================================================

# Flash Attention (opcional)
try:
    from inference_pio.plugins.flash_attention import (
        flash_attention,
        flash_attention_backward,
        flash_attention_v3_mqa_forward,
        get_version_info,
    )
    FLASH_ATTENTION_AVAILABLE = True
    logger.info("Flash Attention disponível")
except ImportError as e:
    FLASH_ATTENTION_AVAILABLE = False
    logger.debug(f"Flash Attention não disponível: {e}")

# Flash Attention Pascal (opcional)
try:
    from inference_pio.plugins.flash_attention import (
        flash_attention_pascal,
        FlashAttentionPascal,
    )
    FLASH_ATTENTION_PASCAL_AVAILABLE = flash_attention_pascal.is_available() if flash_attention_pascal else False
    logger.info("Flash Attention Pascal disponível")
except ImportError as e:
    FLASH_ATTENTION_PASCAL_AVAILABLE = False
    flash_attention_pascal = None
    logger.debug(f"Flash Attention Pascal não disponível: {e}")

# Flash Attention Pascal V4 Otimizado (opcional)
try:
    from inference_pio.plugins.flash_attention import (
        flash_attention_pascal_v4,
        FlashAttentionPascalV4,
        get_flash_attention_v4,
    )
    FLASH_ATTENTION_PASCAL_V4_AVAILABLE = flash_attention_pascal_v4.is_available() if flash_attention_pascal_v4 else False
    logger.info("Flash Attention Pascal V4 Otimizado disponível")
except ImportError as e:
    FLASH_ATTENTION_PASCAL_V4_AVAILABLE = False
    flash_attention_pascal_v4 = None
    logger.debug(f"Flash Attention Pascal V4 não disponível: {e}")

# precompute_freqs_cis CUDA (opcional)
try:
    from inference_pio.plugins.cuda.freqs_cis.precompute_freqs_cis_wrapper import (
        precompute_freqs_cis as precompute_freqs_cis_cuda,
        is_cuda_available as freqs_cis_cuda_available,
    )
    FREQS_CIS_CUDA_AVAILABLE = True
    logger.info("precompute_freqs_cis CUDA disponível")
except ImportError as e:
    FREQS_CIS_CUDA_AVAILABLE = False
    logger.debug(f"precompute_freqs_cis CUDA não disponível: {e}")

# GPU detection (opcional)
try:
    from inference_pio.plugins.cuda.utils.cuda_features import get_compute_capability
except ImportError:
    def get_compute_capability() -> Tuple[int, int]:
        """Fallback se CUDA não disponível."""
        return (0, 0)

# Flash logger (opcional)
try:
    from inference_pio.utils.flash_logger import (
        log_backend_selection,
        log_flash_status,
        log_fallback,
    )
except ImportError:
    def log_backend_selection(*args, **kwargs):
        pass

    def log_flash_status(*args, **kwargs):
        pass

    def log_fallback(*args, **kwargs):
        pass


# ============================================================================
# OPERAÇÕES BÁSICAS DE TENSOR
# ============================================================================


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    """
    Softmax activation function.

    Args:
        x: Input tensor
        axis: Axis along which to compute softmax

    Returns:
        Tensor with softmax applied
    """
    return x.softmax()


def silu(x: Tensor) -> Tensor:
    """
    SiLU (Sigmoid Linear Unit) activation function.

    Args:
        x: Input tensor

    Returns:
        Tensor with SiLU applied
    """
    return x.silu()


def rms_norm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """
    RMSNorm (Root Mean Square Layer Normalization).

    Args:
        x: Input tensor
        weight: Scale weight tensor
        eps: Epsilon for numerical stability

    Returns:
        Tensor with RMSNorm applied
    """
    return x.rms_norm(weight, eps)


def matmul(a: Tensor, b: Tensor) -> Tensor:
    """
    Matrix multiplication.

    Args:
        a: First matrix tensor
        b: Second matrix tensor

    Returns:
        Tensor with matrix product
    """
    return a.matmul(b)


def linear(x: Tensor, weight: Tensor, bias: Tensor = None) -> Tensor:
    """
    Linear transformation.

    Args:
        x: Input tensor
        weight: Weight tensor
        bias: Optional bias tensor

    Returns:
        Tensor with linear transformation applied
    """
    return x.linear(weight, bias)


def apply_rotary_emb(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple:
    """
    Apply Rotary Position Embeddings (RoPE).

    Args:
        q: Query tensor
        k: Key tensor
        cos: Pre-computed cosine values
        sin: Pre-computed sine values

    Returns:
        Tuple of (rotated_q, rotated_k)
    """
    return q.rope(k, cos, sin)


# ============================================================================
# PRECOMPUTE FREQS_CIS (RoPE)
# ============================================================================


def precompute_freqs_cis(
    dim: int,
    end: int,
    theta: float = 10000.0,
    use_cuda: Optional[bool] = None
) -> Tuple[Tensor, Tensor]:
    """
    Pré-computar freqs_cis para RoPE (Rotary Position Embeddings).

    Usa implementação CUDA quando disponível para aceleração significativa.

    Args:
        dim: Dimensão do embedding (deve ser par)
        end: Comprimento da sequência
        theta: Parâmetro de frequência (default: 10000.0)
        use_cuda: Se True, usa CUDA; se False, usa Python; se None, auto-detect

    Returns:
        Tuple (cos, sin) como Tensors

    Raises:
        ValueError: Se parâmetros são inválidos

    Example:
        >>> cos, sin = precompute_freqs_cis(dim=128, end=512)
        >>> q_rot, k_rot = apply_rotary_emb(q, k, cos, sin)
    """
    # Validar parâmetros
    if dim <= 0 or dim % 2 != 0:
        raise ValueError(f"dim must be positive even, got {dim}")
    if end <= 0:
        raise ValueError(f"end must be positive, got {end}")
    if theta <= 0.0:
        raise ValueError(f"theta must be positive, got {theta}")

    # Tentar CUDA primeiro se disponível
    if use_cuda is None:
        use_cuda = FREQS_CIS_CUDA_AVAILABLE

    if use_cuda and FREQS_CIS_CUDA_AVAILABLE:
        try:
            cos_data, sin_data = precompute_freqs_cis_cuda(dim, end, theta)
            cos = Tensor([end, dim], cos_data)
            sin = Tensor([end, dim], sin_data)
            logger.debug(f"precompute_freqs_cis: CUDA usado para dim={dim}, end={end}")
            return cos, sin
        except Exception as e:
            logger.warning(f"precompute_freqs_cis CUDA falhou, fallback Python: {e}")

    # Fallback para Python
    freqs = [1.0 / (theta ** ((i * 2) / dim)) for i in range(dim // 2)]
    t = [float(i) for i in range(end)]

    cos_data = []
    sin_data = []
    for ti in t:
        for f in freqs:
            val = ti * f
            cos_val = math.cos(val)
            sin_val = math.sin(val)
            # Append twice for real/imag equivalent in simplified RoPE
            cos_data.extend([cos_val, cos_val])
            sin_data.extend([sin_val, sin_val])

    cos = Tensor([end, dim], cos_data)
    sin = Tensor([end, dim], sin_data)

    logger.debug(f"precompute_freqs_cis: Python usado para dim={dim}, end={end}")
    return cos, sin


# ============================================================================
# FLASH ATTENTION
# ============================================================================


def attention_forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    causal: bool = False,
    use_flash: Optional[bool] = None,
    flash_threshold: int = 128
) -> Tensor:
    """
    Forward pass de attention com Flash Attention Pascal e auto-detect.

    Auto-detect:
    - Pascal (sm_61): Usa kernels otimizados
    - Hopper (sm_90+): Usa TMA/WGMMA real
    - CPU/Outros: Fallback Python

    Args:
        q: Query tensor [batch, heads, seq_len, head_dim]
        k: Key tensor [batch, heads, seq_len, head_dim]
        v: Value tensor [batch, heads, seq_len, head_dim]
        causal: Se True, aplica causal mask
        use_flash: Se True, usa Flash Attention; se None, auto-detect
        flash_threshold: Threshold mínimo de seq_len para usar Flash

    Returns:
        Output tensor [batch, heads, seq_len, head_dim]
    """
    # Extrair dimensões
    q_shape = q.shape
    batch_size = q_shape[0]
    num_heads = q_shape[1]
    seq_len = q_shape[2]
    head_dim = q_shape[3]

    # Detectar arquitetura GPU
    gpu_arch = _get_gpu_arch()

    # Decidir se usa Flash Attention
    if use_flash is None:
        use_flash = seq_len >= flash_threshold

    if use_flash:
        # Tentar Flash Attention baseado em arquitetura
        if gpu_arch < 70:
            # Pascal (sm_61)
            result = _flash_pascal_forward(
                q, k, v, batch_size, num_heads, seq_len, head_dim, causal
            )
            if result is not None:
                log_backend_selection("FLASH_PASCAL", gpu_arch, seq_len)
                return result
        elif gpu_arch >= 90:
            # Hopper (sm_90+)
            result = _flash_hopper_forward(
                q, k, v, batch_size, num_heads, seq_len, head_dim, causal
            )
            if result is not None:
                log_backend_selection("FLASH_HOPPER", gpu_arch, seq_len)
                return result
        else:
            # Volta/Turing/Ampere - usar Flash Attention genérico
            result = _flash_generic_forward(
                q, k, v, batch_size, num_heads, seq_len, head_dim, causal
            )
            if result is not None:
                log_backend_selection("FLASH_GENERIC", gpu_arch, seq_len)
                return result

    # Fallback para attention padrão
    logger.debug(f"Attention padrão usado para seq_len={seq_len}")
    return _standard_attention_forward(q, k, v, causal=causal)


def _get_gpu_arch() -> int:
    """
    Obter arquitetura GPU como inteiro.

    Returns:
        Arquitetura como inteiro (ex: 61, 90) ou 0 se indisponível
    """
    try:
        major, minor = get_compute_capability()
        return major * 10 + minor
    except Exception:
        return 0


def _flash_pascal_forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool
) -> Optional[Tensor]:
    """
    Forward pass com Flash Attention Pascal (V4 > V3 > V2 > V1).

    Args:
        q: Query tensor
        k: Key tensor
        v: Value tensor
        batch_size: Batch size
        num_heads: Número de heads
        seq_len: Sequence length
        head_dim: Head dimension
        causal: Se aplica causal mask

    Returns:
        Output tensor ou None se falhar
    """
    # Tentar V4 Otimizado primeiro (prioridade máxima)
    if FLASH_ATTENTION_PASCAL_V4_AVAILABLE and flash_attention_pascal_v4 is not None:
        try:
            scale = 1.0 / (head_dim ** 0.5)
            q_ptr = q._handle.contents.data if hasattr(q, '_handle') else None
            k_ptr = k._handle.contents.data if hasattr(k, '_handle') else None
            v_ptr = v._handle.contents.data if hasattr(v, '_handle') else None

            if all([q_ptr, k_ptr, v_ptr]):
                output_shape = [batch_size, num_heads, seq_len, head_dim]
                output = Tensor(output_shape, [0.0] * sum(output_shape))
                o_ptr = output._handle.contents.data if hasattr(output, '_handle') else None

                ret = flash_attention_pascal_v4.forward(
                    q_ptr, k_ptr, v_ptr, o_ptr,
                    batch_size=batch_size,
                    num_heads=num_heads,
                    seq_len=seq_len,
                    head_dim=head_dim,
                    scale=scale,
                    causal=causal
                )

                if ret == 0:
                    logger.debug(f"Flash Attention Pascal V4 OTIMIZADO usado para seq_len={seq_len}")
                    return output
                else:
                    logger.warning(f"Flash Attention V4 falhou com erro {ret}, tentando V1/V2")
        except Exception as e:
            logger.warning(f"Flash Attention V4 exception: {e}, tentando V1/V2")

    # Fallback para V1/V2
    if not FLASH_ATTENTION_PASCAL_AVAILABLE or flash_attention_pascal is None:
        return None

    try:
        # Calcular scale
        scale = 1.0 / (head_dim ** 0.5)

        # Obter ponteiros para dados
        q_ptr = q._handle.contents.data if hasattr(q, '_handle') else None
        k_ptr = k._handle.contents.data if hasattr(k, '_handle') else None
        v_ptr = v._handle.contents.data if hasattr(v, '_handle') else None

        if not all([q_ptr, k_ptr, v_ptr]):
            logger.debug("Não foi possível obter ponteiros para tensores")
            return None

        # Alocar tensor de output
        output_shape = [batch_size, num_heads, seq_len, head_dim]
        output = Tensor(output_shape, [0.0] * sum(output_shape))
        o_ptr = output._handle.contents.data if hasattr(output, '_handle') else None

        # Chamar Flash Attention Pascal V1/V2
        ret = flash_attention_pascal.forward(
            q_ptr, k_ptr, v_ptr, o_ptr,
            batch_size=batch_size,
            num_heads=num_heads,
            seq_len=seq_len,
            head_dim=head_dim,
            scale=scale,
            use_optimized=True
        )

        if ret == 0:
            logger.debug(f"Flash Pascal usado para seq_len={seq_len}")
            return output
        else:
            logger.warning(f"Flash Pascal retornou erro {ret}")
            return None

    except Exception as e:
        logger.warning(f"Flash Pascal falhou: {e}")
        return None


def _flash_hopper_forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool
) -> Optional[Tensor]:
    """
    Forward pass com Flash Attention Hopper.

    Args:
        q: Query tensor
        k: Key tensor
        v: Value tensor
        batch_size: Batch size
        num_heads: Número de heads
        seq_len: Sequence length
        head_dim: Head dimension
        causal: Se aplica causal mask

    Returns:
        Output tensor ou None se falhar
    """
    if not FLASH_ATTENTION_AVAILABLE:
        return None

    try:
        # Obter ponteiros para dados
        q_ptr = q._handle.contents.data if hasattr(q, '_handle') else None
        k_ptr = k._handle.contents.data if hasattr(k, '_handle') else None
        v_ptr = v._handle.contents.data if hasattr(v, '_handle') else None

        if not all([q_ptr, k_ptr, v_ptr]):
            return None

        # Alocar tensor de output
        output_shape = [batch_size, num_heads, seq_len, head_dim]
        output = Tensor(output_shape, [0.0] * sum(output_shape))
        o_ptr = output._handle.contents.data if hasattr(output, '_handle') else None

        # Chamar Flash Attention (auto-dispatch para Hopper)
        result = flash_attention(
            q_ptr, k_ptr, v_ptr, o_ptr,
            batch_size, num_heads, seq_len, head_dim,
            causal=causal
        )

        if result == 0:
            logger.debug(f"Flash Hopper usado para seq_len={seq_len}")
            return output
        else:
            logger.warning(f"Flash Hopper retornou erro {result}")
            return None

    except Exception as e:
        logger.warning(f"Flash Hopper falhou: {e}")
        return None


def _flash_generic_forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool
) -> Optional[Tensor]:
    """
    Forward pass com Flash Attention genérico (Volta/Turing/Ampere).

    Args:
        q: Query tensor
        k: Key tensor
        v: Value tensor
        batch_size: Batch size
        num_heads: Número de heads
        seq_len: Sequence length
        head_dim: Head dimension
        causal: Se aplica causal mask

    Returns:
        Output tensor ou None se falhar
    """
    if not FLASH_ATTENTION_AVAILABLE:
        return None

    try:
        # Obter ponteiros para dados
        q_ptr = q._handle.contents.data if hasattr(q, '_handle') else None
        k_ptr = k._handle.contents.data if hasattr(k, '_handle') else None
        v_ptr = v._handle.contents.data if hasattr(v, '_handle') else None

        if not all([q_ptr, k_ptr, v_ptr]):
            return None

        # Alocar tensor de output
        output_shape = [batch_size, num_heads, seq_len, head_dim]
        output = Tensor(output_shape, [0.0] * sum(output_shape))
        o_ptr = output._handle.contents.data if hasattr(output, '_handle') else None

        # Chamar Flash Attention (auto-dispatch)
        result = flash_attention(
            q_ptr, k_ptr, v_ptr, o_ptr,
            batch_size, num_heads, seq_len, head_dim,
            causal=causal
        )

        if result == 0:
            logger.debug(f"Flash Attention usado para seq_len={seq_len}")
            return output
        else:
            logger.warning(f"Flash Attention retornou erro {result}")
            return None

    except Exception as e:
        logger.warning(f"Flash Attention falhou: {e}")
        return None


def _standard_attention_forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    causal: bool = False
) -> Tensor:
    """
    Implementação padrão de attention (fallback).

    Args:
        q: Query tensor
        k: Key tensor
        v: Value tensor
        causal: Se True, aplica causal mask

    Returns:
        Output tensor
    """
    # Usar scaled_dot_product_attention do backend
    from .backend import scaled_dot_product_attention

    output = scaled_dot_product_attention(q, k, v, is_causal=causal)
    return output


def attention_backward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    do: Tensor,
    causal: bool = False,
    use_flash: Optional[bool] = None
) -> Tuple[Tensor, Tensor, Tensor]:
    """
    Backward pass de attention com Flash Attention opcional.

    Args:
        q: Query tensor
        k: Key tensor
        v: Value tensor
        o: Output tensor (do forward)
        do: Gradiente de output
        causal: Se True, aplica causal mask
        use_flash: Se True, usa Flash Attention; se None, auto-detect

    Returns:
        Tuple (dq, dk, dv) - gradientes de q, k, v
    """
    if use_flash is None:
        use_flash = FLASH_ATTENTION_AVAILABLE or FLASH_ATTENTION_PASCAL_AVAILABLE

    if use_flash and FLASH_ATTENTION_PASCAL_AVAILABLE:
        # Tentar Flash Pascal backward
        result = _flash_pascal_backward(q, k, v, o, do, causal)
        if result is not None:
            return result

    if use_flash and FLASH_ATTENTION_AVAILABLE:
        # Tentar Flash Attention backward genérico
        result = _flash_generic_backward(q, k, v, o, do, causal)
        if result is not None:
            return result

    # Fallback para backward padrão
    return _standard_attention_backward(q, k, v, o, do, causal=causal)


def _flash_pascal_backward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    do: Tensor,
    causal: bool
) -> Optional[Tuple[Tensor, Tensor, Tensor]]:
    """
    Backward pass com Flash Attention Pascal.

    Args:
        q: Query tensor
        k: Key tensor
        v: Value tensor
        o: Output tensor
        do: Gradiente de output
        causal: Se aplica causal mask

    Returns:
        Tuple (dq, dk, dv) ou None se falhar
    """
    # Nota: Flash Attention Pascal atualmente só tem forward
    # Backward será implementado em versão futura
    return None


def _flash_generic_backward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    do: Tensor,
    causal: bool
) -> Optional[Tuple[Tensor, Tensor, Tensor]]:
    """
    Backward pass com Flash Attention genérico.

    Args:
        q: Query tensor
        k: Key tensor
        v: Value tensor
        o: Output tensor
        do: Gradiente de output
        causal: Se aplica causal mask

    Returns:
        Tuple (dq, dk, dv) ou None se falhar
    """
    try:
        # Obter ponteiros
        q_ptr = q._handle.contents.data if hasattr(q, '_handle') else None
        k_ptr = k._handle.contents.data if hasattr(k, '_handle') else None
        v_ptr = v._handle.contents.data if hasattr(v, '_handle') else None
        o_ptr = o._handle.contents.data if hasattr(o, '_handle') else None
        do_ptr = do._handle.contents.data if hasattr(do, '_handle') else None

        if not all([q_ptr, k_ptr, v_ptr, o_ptr, do_ptr]):
            return None

        # Alocar gradientes
        dq = Tensor(q.shape, [0.0] * sum(q.shape))
        dk = Tensor(k.shape, [0.0] * sum(k.shape))
        dv = Tensor(v.shape, [0.0] * sum(v.shape))

        dq_ptr = dq._handle.contents.data if hasattr(dq, '_handle') else None
        dk_ptr = dk._handle.contents.data if hasattr(dk, '_handle') else None
        dv_ptr = dv._handle.contents.data if hasattr(dv, '_handle') else None

        # Extrair dimensões
        batch_size = q.shape[0]
        num_heads = q.shape[1]
        seq_len = q.shape[2]
        head_dim = q.shape[3]

        # Chamar Flash Attention backward
        result = flash_attention_backward(
            q_ptr, k_ptr, v_ptr, o_ptr, do_ptr,
            dq_ptr, dk_ptr, dv_ptr,
            batch_size, num_heads, seq_len, head_dim,
            causal=causal
        )

        if result == 0:
            return dq, dk, dv
        else:
            logger.warning(f"Flash Attention backward retornou erro {result}")
            return None

    except Exception as e:
        logger.warning(f"Flash Attention backward falhou: {e}")
        return None


def _standard_attention_backward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    do: Tensor,
    causal: bool = False
) -> Tuple[Tensor, Tensor, Tensor]:
    """
    Implementação padrão de backward (fallback).

    Nota: Implementação simplificada - em produção, usar autograd.
    """
    # Implementação simplificada - retornar zeros
    # Em produção, usar backpropagation automática
    dq = Tensor(q.shape, [0.0] * sum(q.shape))
    dk = Tensor(k.shape, [0.0] * sum(k.shape))
    dv = Tensor(v.shape, [0.0] * sum(v.shape))
    return dq, dk, dv


# ============================================================================
# UTILITÁRIOS
# ============================================================================


def get_acceleration_info() -> dict:
    """
    Obter informações sobre acelerações disponíveis.

    Returns:
        Dict com informações de disponibilidade
    """
    info = {
        "flash_attention": FLASH_ATTENTION_AVAILABLE,
        "flash_attention_pascal": FLASH_ATTENTION_PASCAL_AVAILABLE,
        "freqs_cis_cuda": FREQS_CIS_CUDA_AVAILABLE,
    }

    if FLASH_ATTENTION_AVAILABLE:
        try:
            info["flash_version"] = get_version_info()
        except Exception:
            pass

    # Adicionar arquitetura GPU
    try:
        major, minor = get_compute_capability()
        info["gpu_arch"] = f"{major}.{minor}"
        info["gpu_arch_int"] = major * 10 + minor
    except Exception:
        info["gpu_arch"] = "unknown"

    return info


def set_flash_attention_threshold(threshold: int):
    """
    Configurar threshold mínimo para usar Flash Attention.

    Args:
        threshold: Mínimo seq_len para usar Flash Attention
    """
    global _flash_attention_threshold
    _flash_attention_threshold = threshold
    logger.info(f"Flash Attention threshold configurado: {threshold}")


_flash_attention_threshold = 128


# ============================================================================
# INICIALIZAÇÃO
# ============================================================================


def init():
    """Inicializar módulo tensor_ops."""
    logger.info("Inicializando tensor_ops...")
    info = get_acceleration_info()
    for key, value in info.items():
        logger.info(f"  {key}: {value}")


# Auto-inicializar
init()


# ============================================================================
# EXPORTS
# ============================================================================


__all__ = [
    # Operações básicas
    "softmax",
    "silu",
    "rms_norm",
    "matmul",
    "linear",
    "apply_rotary_emb",

    # RoPE
    "precompute_freqs_cis",

    # Attention
    "attention_forward",
    "attention_backward",
    "_standard_attention_forward",
    "_standard_attention_backward",

    # Flash Attention Pascal
    "_flash_pascal_forward",
    "_flash_pascal_backward",

    # Utilitários
    "get_acceleration_info",
    "set_flash_attention_threshold",
    "FLASH_ATTENTION_AVAILABLE",
    "FLASH_ATTENTION_PASCAL_AVAILABLE",
    "FREQS_CIS_CUDA_AVAILABLE",
]
