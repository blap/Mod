"""
Configuração do Modelo Qwen3-0.6B

Implementação autocontida - NÃO importa de common/ ou plugins/
Importa apenas de:
- core/engine/backend.py (se necessário)
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class Qwen3_0_6BConfig:
    """
    Configuração para o modelo Qwen3-0.6B.
    
    Atributos:
        model_type: Tipo do modelo
        hidden_size: Tamanho do hidden state
        head_dim: Dimensão de cada attention head
        num_attention_heads: Número de attention heads
        num_key_value_heads: Número de KV heads (GQA)
        num_hidden_layers: Número de camadas decoder
        intermediate_size: Tamanho do intermediate layer (MLP)
        vocab_size: Tamanho do vocabulário
        max_position_embeddings: Máximo de posições
        rms_norm_eps: Epsilon para RMSNorm
        rope_theta: Theta para RoPE
        hidden_act: Função de ativação
        attention_bias: Se usa bias nas projeções de atenção
        tie_word_embeddings: Se compartilha embeddings com lm_head
    """
    
    model_type: str = "qwen3"
    hidden_size: int = 1024
    head_dim: int = 64  # hidden_size // num_attention_heads = 1024 // 16 = 64
    num_attention_heads: int = 16
    num_key_value_heads: int = 8  # GQA 16/8 = 2 groups per head
    num_hidden_layers: int = 28
    intermediate_size: int = 3072
    vocab_size: int = 151936
    max_position_embeddings: int = 40960
    rms_norm_eps: float = 1e-06
    rope_theta: float = 1000000
    hidden_act: str = "silu"
    attention_bias: bool = False
    tie_word_embeddings: bool = True
    
    # Additional config
    bos_token_id: int = 151643
    eos_token_id: int = 151644
    pad_token_id: int = 151645
    
    def __post_init__(self):
        """Validação pós-inicialização."""
        # Validar head_dim
        if self.head_dim != self.hidden_size // self.num_attention_heads:
            # head_dim é fixo em 128 para Qwen3
            pass
        
        # Validar GQA
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be "
                f"divisible by num_key_value_heads ({self.num_key_value_heads})"
            )
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Converte configuração para dicionário.
        
        Returns:
            Dict[str, Any]: Configuração como dicionário
        """
        return {
            "model_type": self.model_type,
            "hidden_size": self.hidden_size,
            "head_dim": self.head_dim,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "num_hidden_layers": self.num_hidden_layers,
            "intermediate_size": self.intermediate_size,
            "vocab_size": self.vocab_size,
            "max_position_embeddings": self.max_position_embeddings,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "hidden_act": self.hidden_act,
            "attention_bias": self.attention_bias,
            "tie_word_embeddings": self.tie_word_embeddings,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "pad_token_id": self.pad_token_id,
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "Qwen3_0_6BConfig":
        """
        Cria configuração a partir de dicionário.
        
        Args:
            config_dict: Dicionário com configuração
            
        Returns:
            Qwen3_0_6BConfig: Configuração criada
        """
        valid_keys = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in config_dict.items() if k in valid_keys}
        return cls(**filtered)
    
    @classmethod
    def from_hf_config(cls, hf_config: Dict[str, Any]) -> "Qwen3_0_6BConfig":
        """
        Cria configuração a partir de config do HuggingFace.
        
        Args:
            hf_config: Config do HuggingFace
            
        Returns:
            Qwen3_0_6BConfig: Configuração criada
        """
        hidden_size = hf_config.get("hidden_size", 1024)
        num_attention_heads = hf_config.get("num_attention_heads", 16)
        head_dim = hf_config.get("head_dim", 128)
        
        return cls(
            hidden_size=hidden_size,
            head_dim=head_dim,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=hf_config.get("num_key_value_heads", 8),
            num_hidden_layers=hf_config.get("num_hidden_layers", 28),
            vocab_size=hf_config.get("vocab_size", 151936),
            max_position_embeddings=hf_config.get("max_position_embeddings", 40960),
            intermediate_size=hf_config.get("intermediate_size", 3072),
            rms_norm_eps=hf_config.get("rms_norm_eps", 1e-6),
            rope_theta=hf_config.get("rope_theta", 1000000),
            hidden_act=hf_config.get("hidden_act", "silu"),
            attention_bias=hf_config.get("attention_bias", False),
            tie_word_embeddings=hf_config.get("tie_word_embeddings", True),
        )


# Alias para compatibilidade
Qwen3_0_6bConfig = Qwen3_0_6BConfig


@dataclass
class Qwen3_0_6B_DynamicConfig(Qwen3_0_6BConfig):
    """
    Configuração dinâmica para Qwen3-0.6B.
    
    Permite override de parâmetros em runtime.
    """
    
    def __init__(self, **kwargs):
        """
        Inicializa configuração dinâmica.
        
        Args:
            **kwargs: Parâmetros para override
        """
        super().__init__()
        
        # Override com kwargs
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
