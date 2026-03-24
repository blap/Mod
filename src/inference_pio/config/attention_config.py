"""Configuração de Attention."""

from dataclasses import dataclass, field
from typing import Optional, Literal


@dataclass
class AttentionConfig:
    """
    Configuração para camada de Attention.

    Attributes:
        num_heads: Número de query heads (default: 32)
        num_heads_kv: Número de key/value heads (default: None = MHA)
        head_dim: Dimensão de cada head (default: 128)
        causal: Se True, aplica causal mask (default: True)
        backend: Backend de atenção ("auto", "pascal", "hopper", "standard")
        flash_threshold: Mínimo seq_len para usar Flash Attention (default: 128)
        use_flash: Se True, força Flash Attention; se False, desliga; se None, auto
    """

    num_heads: int = 32
    num_heads_kv: Optional[int] = None
    head_dim: int = 128
    causal: bool = True
    backend: Literal["auto", "pascal", "hopper", "standard"] = "auto"
    flash_threshold: int = 128
    use_flash: Optional[bool] = None

    def __post_init__(self):
        """Validar configuração após inicialização."""
        if self.num_heads <= 0:
            raise ValueError(f"num_heads deve ser positivo, got {self.num_heads}")
        if self.head_dim <= 0 or self.head_dim % 2 != 0:
            raise ValueError(f"head_dim deve ser positivo e par, got {self.head_dim}")
        if self.flash_threshold < 0:
            raise ValueError(f"flash_threshold deve ser não-negativo, got {self.flash_threshold}")

        # Se num_heads_kv não especificado, usar MHA (igual a num_heads)
        if self.num_heads_kv is None:
            self.num_heads_kv = self.num_heads

    @classmethod
    def auto_configure(cls, gpu_arch: int) -> "AttentionConfig":
        """
        Auto-configurar backend baseado em arquitetura GPU.

        Args:
            gpu_arch: Arquitetura GPU como inteiro (ex: 61 para Pascal, 90 para Hopper)

        Returns:
            AttentionConfig configurado para a arquitetura

        Example:
            >>> config = AttentionConfig.auto_configure(61)
            >>> config.backend
            'pascal'
        """
        if gpu_arch < 70:
            # Pascal (sm_61) e anteriores
            return cls(backend="pascal")
        elif gpu_arch >= 90:
            # Hopper (sm_90) e posteriores
            return cls(backend="hopper")
        else:
            # Volta, Turing, Ampere (sm_70-sm_89)
            return cls(backend="standard")

    @classmethod
    def from_dict(cls, config_dict: dict) -> "AttentionConfig":
        """
        Criar AttentionConfig a partir de dicionário.

        Args:
            config_dict: Dicionário com chaves de configuração

        Returns:
            Instância de AttentionConfig

        Example:
            >>> config = AttentionConfig.from_dict({"num_heads": 16, "causal": False})
        """
        valid_keys = {
            "num_heads", "num_heads_kv", "head_dim", "causal",
            "backend", "flash_threshold", "use_flash"
        }
        filtered = {k: v for k, v in config_dict.items() if k in valid_keys}
        return cls(**filtered)

    def to_dict(self) -> dict:
        """
        Converter para dicionário.

        Returns:
            Dicionário com configuração
        """
        return {
            "num_heads": self.num_heads,
            "num_heads_kv": self.num_heads_kv,
            "head_dim": self.head_dim,
            "causal": self.causal,
            "backend": self.backend,
            "flash_threshold": self.flash_threshold,
            "use_flash": self.use_flash,
        }

    def get_effective_backend(self, gpu_arch: int) -> str:
        """
        Obter backend efetivo baseado em configuração e arquitetura.

        Args:
            gpu_arch: Arquitetura GPU como inteiro

        Returns:
            Backend efetivo ("pascal", "hopper", ou "standard")
        """
        if self.backend != "auto":
            return self.backend

        # Auto-detect baseado em arquitetura
        if gpu_arch < 70:
            return "pascal"
        elif gpu_arch >= 90:
            return "hopper"
        else:
            return "standard"


@dataclass
class FlashAttentionConfig:
    """
    Configuração específica para Flash Attention.

    Attributes:
        enabled: Se True, habilita Flash Attention
        version: Versão do Flash Attention ("v1", "v2", "v3", "auto")
        pascal_optimized: Se True, usa versão otimizada para Pascal
        max_seq_len: Máximo seq_len para usar Flash (0 = ilimitado)
        memory_efficient: Se True, usa modo economizador de memória
    """

    enabled: bool = True
    version: Literal["v1", "v2", "v3", "auto"] = "auto"
    pascal_optimized: bool = True
    max_seq_len: int = 0
    memory_efficient: bool = False

    def is_applicable(self, seq_len: int, gpu_arch: int) -> bool:
        """
        Verificar se Flash Attention é aplicável.

        Args:
            seq_len: Comprimento da sequência
            gpu_arch: Arquitetura GPU

        Returns:
            True se Flash Attention pode ser usado
        """
        if not self.enabled:
            return False

        if self.max_seq_len > 0 and seq_len > self.max_seq_len:
            return False

        # Verificar suporte por arquitetura
        if gpu_arch < 61:
            return False

        return True


@dataclass
class BackendConfig:
    """
    Configuração de backend com auto-detecção.

    Attributes:
        gpu_arch: Arquitetura GPU detectada
        attention: Configuração de attention
        flash: Configuração de Flash Attention
    """

    gpu_arch: int = 0
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    flash: FlashAttentionConfig = field(default_factory=FlashAttentionConfig)

    @classmethod
    def auto_detect(cls) -> "BackendConfig":
        """
        Auto-detectar configuração baseada em hardware.

        Returns:
            BackendConfig configurado para hardware atual
        """
        from inference_pio.plugins.cuda.utils.cuda_features import get_compute_capability

        major, minor = get_compute_capability()
        gpu_arch = major * 10 + minor

        return cls(
            gpu_arch=gpu_arch,
            attention=AttentionConfig.auto_configure(gpu_arch),
            flash=FlashAttentionConfig(),
        )

    def should_use_flash(self, seq_len: int) -> bool:
        """
        Decidir se usa Flash Attention.

        Args:
            seq_len: Comprimento da sequência

        Returns:
            True se Flash Attention deve ser usado
        """
        if self.attention.use_flash is not None:
            return self.attention.use_flash

        if seq_len < self.attention.flash_threshold:
            return False

        return self.flash.is_applicable(seq_len, self.gpu_arch)


__all__ = [
    "AttentionConfig",
    "FlashAttentionConfig",
    "BackendConfig",
]
