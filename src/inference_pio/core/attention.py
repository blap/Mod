"""
Módulo de Attention com Flash Attention integrado.

Fornece:
- Attention padrão com fallback automático
- Flash Attention Pascal para sm_61
- Flash Attention Hopper para sm_90+
- Suporte a causal mask
- Suporte a GQA/MQA
- Auto-detect de backend baseado em arquitetura GPU

Usage:
    from inference_pio.core.attention import Attention, AttentionBackend

    # Configurar com auto-detect
    config = {
        "num_heads": 32,
        "num_heads_kv": 8,  # GQA (opcional)
        "head_dim": 128,
        "causal": True,
        "backend": "auto",  # auto-detecta baseado em hardware
    }

    attention = Attention(config)

    # Forward
    output = attention.forward(q, k, v, causal=True)

    # Backward
    dq, dk, dv = attention.backward(q, k, v, output, do, causal=True)

Autor: Inference PIO Team
Data: 2026-03-16
"""

import logging
from enum import Enum
from typing import Optional, Tuple, Dict, Any

logger = logging.getLogger(__name__)

# ============================================================================
# IMPORTS
# ============================================================================

try:
    from .engine.backend import Tensor
    from .engine.tensor_ops import (
        attention_forward,
        attention_backward,
        _standard_attention_forward,
        _standard_attention_backward,
        FLASH_ATTENTION_AVAILABLE,
    )
    BACKEND_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Backend não disponível: {e}")
    BACKEND_AVAILABLE = False
    Tensor = None

# Importar Flash Attention Pascal
try:
    from inference_pio.plugins.flash_attention import (
        flash_attention_pascal,
        FLASH_ATTENTION_AVAILABLE as PASCAL_AVAILABLE,
    )
except ImportError:
    flash_attention_pascal = None
    PASCAL_AVAILABLE = False

# Importar utilitários de GPU
try:
    from inference_pio.plugins.cuda.utils.cuda_features import get_compute_capability
except ImportError:
    def get_compute_capability() -> Tuple[int, int]:
        """Fallback se CUDA não disponível."""
        return (0, 0)

# Importar logger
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
# ENUM DE BACKEND
# ============================================================================


class AttentionBackend(Enum):
    """
    Backend de Attention disponível.

    Values:
        AUTO: Auto-detect baseado em hardware
        FLASH_PASCAL: Flash Attention para Pascal (sm_61)
        FLASH_HOPPER: Flash Attention para Hopper (sm_90+)
        STANDARD: Implementação padrão (fallback)
    """

    AUTO = 0
    FLASH_PASCAL = 1
    FLASH_HOPPER = 2
    STANDARD = 3

    @classmethod
    def from_arch(cls, arch: int) -> "AttentionBackend":
        """
        Selecionar backend baseado em arquitetura GPU.

        Args:
            arch: Arquitetura GPU como inteiro (ex: 61, 90)

        Returns:
            Backend recomendado
        """
        if arch < 70:
            return cls.FLASH_PASCAL
        elif arch >= 90:
            return cls.FLASH_HOPPER
        else:
            return cls.STANDARD


# ============================================================================
# CLASSE ATTENTION
# ============================================================================


class Attention:
    """
    Camada de attention com Flash Attention integrado.

    Suporta:
    - Multi-Head Attention (MHA)
    - Grouped Query Attention (GQA)
    - Multi-Query Attention (MQA)
    - Causal mask
    - Flash Attention Pascal (sm_61)
    - Flash Attention Hopper (sm_90+)
    - Auto-detect de backend baseado em hardware
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Inicializar camada de attention.

        Args:
            config: Configuração de attention
                - num_heads: Número de query heads
                - num_heads_kv: Número de key/value heads (opcional, default=num_heads)
                - head_dim: Dimensão de cada head
                - causal: Se True, aplica causal mask
                - backend: Backend ("auto", "pascal", "hopper", "standard")
                - flash_threshold: Mínimo seq_len para usar Flash (default: 128)
        """
        self.config = config
        self.num_heads = config.get("num_heads", 32)
        self.num_heads_kv = config.get("num_heads_kv", self.num_heads)
        self.head_dim = config.get("head_dim", 128)
        self.causal = config.get("causal", True)
        self.flash_threshold = config.get("flash_threshold", 128)
        self.backend_config = config.get("backend", "auto")

        # Detectar arquitetura GPU
        self.gpu_arch = self._get_gpu_arch()

        # Selecionar backend
        self.backend = self._select_backend()

        # Verificar disponibilidade do backend selecionado
        self.backend_available = self._check_backend_availability()

        logger.info(
            f"Attention inicializado: heads={self.num_heads}, "
            f"heads_kv={self.num_heads_kv}, dim={self.head_dim}, "
            f"causal={self.causal}, backend={self.backend.name}, "
            f"gpu_arch={self.gpu_arch}"
        )

        # Logar status do Flash Attention
        if self.backend in (AttentionBackend.FLASH_PASCAL, AttentionBackend.FLASH_HOPPER):
            log_flash_status(
                available=self.backend_available,
                version="pascal" if self.backend == AttentionBackend.FLASH_PASCAL else "hopper"
            )

    def _get_gpu_arch(self) -> int:
        """
        Obter arquitetura GPU como inteiro.

        Returns:
            Arquitetura como inteiro (ex: 61 para Pascal, 90 para Hopper)
        """
        major, minor = get_compute_capability()
        return major * 10 + minor

    def _select_backend(self) -> AttentionBackend:
        """
        Selecionar backend ótimo baseado em hardware e configuração.

        Returns:
            Backend selecionado
        """
        # Se configuração explícita
        if self.backend_config == "pascal":
            return AttentionBackend.FLASH_PASCAL
        elif self.backend_config == "hopper":
            return AttentionBackend.FLASH_HOPPER
        elif self.backend_config == "standard":
            return AttentionBackend.STANDARD

        # Auto-detect baseado em arquitetura
        return AttentionBackend.from_arch(self.gpu_arch)

    def _check_backend_availability(self) -> bool:
        """
        Verificar se backend selecionado está disponível.

        Returns:
            True se backend está disponível
        """
        if self.backend == AttentionBackend.STANDARD:
            return True  # Sempre disponível

        if self.backend == AttentionBackend.FLASH_PASCAL:
            return PASCAL_AVAILABLE and flash_attention_pascal is not None

        if self.backend == AttentionBackend.FLASH_HOPPER:
            # Hopper requer FA3 ou superior
            return FLASH_ATTENTION_AVAILABLE

        return False

    def _should_use_flash(self, seq_len: int) -> bool:
        """
        Decidir se usa Flash Attention baseado em seq_len e disponibilidade.

        Args:
            seq_len: Comprimento da sequência

        Returns:
            True se Flash Attention deve ser usado
        """
        if not self.backend_available:
            return False

        if seq_len < self.flash_threshold:
            return False

        return True

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        causal: Optional[bool] = None
    ) -> Tensor:
        """
        Forward pass de attention.

        Args:
            q: Query tensor [batch, heads, seq_len, head_dim]
            k: Key tensor [batch, heads_kv, seq_len, head_dim]
            v: Value tensor [batch, heads_kv, seq_len, head_dim]
            causal: Se True, aplica causal mask (default: self.causal)

        Returns:
            Output tensor [batch, heads, seq_len, head_dim]
        """
        if causal is None:
            causal = self.causal

        if not BACKEND_AVAILABLE:
            raise RuntimeError("Backend não disponível")

        # Extrair dimensões
        q_shape = q.shape
        seq_len = q_shape[2]

        # Decidir se usa Flash Attention
        use_flash = self._should_use_flash(seq_len)

        # Logar seleção de backend
        if use_flash:
            log_backend_selection(self.backend.name, self.gpu_arch, seq_len)

        # Flash Attention Pascal
        if self.backend == AttentionBackend.FLASH_PASCAL and use_flash:
            return self._flash_pascal_forward(q, k, v, causal)

        # Flash Attention Hopper
        if self.backend == AttentionBackend.FLASH_HOPPER and use_flash:
            return self._flash_hopper_forward(q, k, v, causal)

        # Fallback para atenção padrão
        if use_flash and not self.backend_available:
            log_fallback("backend indisponível", "attention")

        return attention_forward(q, k, v, causal=causal, use_flash=False)

    def _flash_pascal_forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        causal: bool = False
    ) -> Tensor:
        """
        Forward pass com Flash Attention Pascal.

        Args:
            q: Query tensor
            k: Key tensor
            v: Value tensor
            causal: Se aplica causal mask

        Returns:
            Output tensor
        """
        if flash_attention_pascal is None or not flash_attention_pascal.is_available():
            log_fallback("Flash Pascal indisponível", "attention")
            return _standard_attention_forward(q, k, v, causal=causal)

        try:
            # Extrair dimensões
            q_shape = q.shape
            batch_size = q_shape[0]
            num_heads = q_shape[1]
            seq_len = q_shape[2]
            head_dim = q_shape[3]

            # Calcular scale
            scale = 1.0 / (head_dim ** 0.5)

            # Obter ponteiros para dados
            q_ptr = q._handle.contents.data if hasattr(q, '_handle') else None
            k_ptr = k._handle.contents.data if hasattr(k, '_handle') else None
            v_ptr = v._handle.contents.data if hasattr(v, '_handle') else None

            if not all([q_ptr, k_ptr, v_ptr]):
                raise RuntimeError("Não foi possível obter ponteiros para tensores")

            # Alocar tensor de output
            output = Tensor(q_shape, [0.0] * sum(q_shape))
            o_ptr = output._handle.contents.data if hasattr(output, '_handle') else None

            # Chamar Flash Attention Pascal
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
                logger.warning(f"Flash Pascal retornou erro {ret}, fallback")
                return _standard_attention_forward(q, k, v, causal=causal)

        except Exception as e:
            logger.warning(f"Flash Pascal falhou: {e}, fallback")
            return _standard_attention_forward(q, k, v, causal=causal)

    def _flash_hopper_forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        causal: bool = False
    ) -> Tensor:
        """
        Forward pass com Flash Attention Hopper.

        Args:
            q: Query tensor
            k: Key tensor
            v: Value tensor
            causal: Se aplica causal mask

        Returns:
            Output tensor
        """
        # Usar implementação padrão do tensor_ops com auto-dispatch
        logger.debug(f"Flash Hopper usado para seq_len={q.shape[2]}")
        return attention_forward(q, k, v, causal=causal, use_flash=True)

    def backward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        o: Tensor,
        do: Tensor,
        causal: Optional[bool] = None
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Backward pass de attention.

        Args:
            q: Query tensor
            k: Key tensor
            v: Value tensor
            o: Output tensor (do forward)
            do: Gradiente de output
            causal: Se True, aplica causal mask

        Returns:
            Tuple (dq, dk, dv) - gradientes de q, k, v
        """
        if causal is None:
            causal = self.causal

        if not BACKEND_AVAILABLE:
            raise RuntimeError("Backend não disponível")

        return attention_backward(q, k, v, o, do, causal=causal)

    def __repr__(self) -> str:
        """Representação em string."""
        return (
            f"Attention(num_heads={self.num_heads}, "
            f"num_heads_kv={self.num_heads_kv}, "
            f"head_dim={self.head_dim}, "
            f"causal={self.causal}, "
            f"backend={self.backend.name}, "
            f"gpu_arch={self.gpu_arch})"
        )


# ============================================================================
# FUNÇÕES DE UTILIDADE
# ============================================================================


def create_attention(
    num_heads: int = 32,
    num_heads_kv: Optional[int] = None,
    head_dim: int = 128,
    causal: bool = True,
    backend: str = "auto",
    flash_threshold: int = 128
) -> Attention:
    """
    Criar camada de attention com configuração.

    Args:
        num_heads: Número de query heads
        num_heads_kv: Número de key/value heads (None = MHA)
        head_dim: Dimensão de cada head
        causal: Se True, aplica causal mask
        backend: Backend ("auto", "pascal", "hopper", "standard")
        flash_threshold: Mínimo seq_len para usar Flash

    Returns:
        Instância de Attention
    """
    config = {
        "num_heads": num_heads,
        "num_heads_kv": num_heads_kv if num_heads_kv is not None else num_heads,
        "head_dim": head_dim,
        "causal": causal,
        "backend": backend,
        "flash_threshold": flash_threshold,
    }

    return Attention(config)


def create_mha_attention(
    num_heads: int = 32,
    head_dim: int = 128,
    causal: bool = True,
    backend: str = "auto"
) -> Attention:
    """
    Criar Multi-Head Attention (MHA).

    Args:
        num_heads: Número de heads
        head_dim: Dimensão de cada head
        causal: Se True, aplica causal mask
        backend: Backend ("auto", "pascal", "hopper", "standard")

    Returns:
        Instância de Attention
    """
    return create_attention(
        num_heads=num_heads,
        num_heads_kv=num_heads,  # MHA: heads_kv = heads
        head_dim=head_dim,
        causal=causal,
        backend=backend
    )


def create_gqa_attention(
    num_heads_q: int = 32,
    num_heads_kv: int = 8,
    head_dim: int = 128,
    causal: bool = True,
    backend: str = "auto"
) -> Attention:
    """
    Criar Grouped Query Attention (GQA).

    Args:
        num_heads_q: Número de query heads
        num_heads_kv: Número de key/value heads
        head_dim: Dimensão de cada head
        causal: Se True, aplica causal mask
        backend: Backend ("auto", "pascal", "hopper", "standard")

    Returns:
        Instância de Attention
    """
    return create_attention(
        num_heads=num_heads_q,
        num_heads_kv=num_heads_kv,
        head_dim=head_dim,
        causal=causal,
        backend=backend
    )


def create_mqa_attention(
    num_heads: int = 32,
    head_dim: int = 128,
    causal: bool = True,
    backend: str = "auto"
) -> Attention:
    """
    Criar Multi-Query Attention (MQA).

    Args:
        num_heads: Número de query heads
        head_dim: Dimensão de cada head
        causal: Se True, aplica causal mask
        backend: Backend ("auto", "pascal", "hopper", "standard")

    Returns:
        Instância de Attention
    """
    return create_attention(
        num_heads=num_heads,
        num_heads_kv=1,  # MQA: single KV head
        head_dim=head_dim,
        causal=causal,
        backend=backend
    )


# ============================================================================
# INICIALIZAÇÃO
# ============================================================================


def init():
    """Inicializar módulo attention."""
    logger.info("Inicializando attention...")
    logger.info(f"  Backend disponível: {BACKEND_AVAILABLE}")
    logger.info(f"  Flash Attention disponível: {FLASH_ATTENTION_AVAILABLE if BACKEND_AVAILABLE else 'N/A'}")
    logger.info(f"  Flash Pascal disponível: {PASCAL_AVAILABLE}")

    major, minor = get_compute_capability()
    logger.info(f"  GPU compute capability: {major}.{minor}")


# Auto-inicializar
init()


# ============================================================================
# EXPORTS
# ============================================================================


__all__ = [
    # Enum
    "AttentionBackend",

    # Classe principal
    "Attention",

    # Funções de criação
    "create_attention",
    "create_mha_attention",
    "create_gqa_attention",
    "create_mqa_attention",

    # Utilitários
    "init",
]
