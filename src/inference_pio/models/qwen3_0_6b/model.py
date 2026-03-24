"""
Qwen3-0.6B Model Implementation

Implementacao autocontida - NAO importa de common/ ou outros modelos
Importa apenas de:
- core/engine/backend.py (Tensor, Module)
- plugins/base/interface.py (IModelPlugin - via injecao)
- layers/* (camadas internas)
- managers/* (gerenciadores internos)
- utils/* (utilitarios internos)
"""

import logging
from typing import Any, Dict, List, Literal, Optional, Tuple

from inference_pio.core.engine.backend import Embedding, Linear, Module, RMSNorm, Tensor
from inference_pio.models.qwen3_0_6b.config import Qwen3_0_6BConfig
from inference_pio.models.qwen3_0_6b.layers.attention import Qwen3Attention
from inference_pio.models.qwen3_0_6b.layers.mlp import Qwen3MLP
from inference_pio.models.qwen3_0_6b.layers.norm import Qwen3RMSNorm
from inference_pio.models.qwen3_0_6b.managers.kv_cache import KVCacheManager
from inference_pio.models.qwen3_0_6b.utils.tokenizer import Qwen3Tokenizer

logger = logging.getLogger(__name__)

DeviceType = Literal["cuda", "cpu", "opencl:intel", "opencl:amd"]


class Qwen3DecoderLayer(Module):
    """Camada decoder para Qwen3-0.6B."""
    
    def __init__(self, config: Qwen3_0_6BConfig, device: str = "cpu",
                 skip_init: bool = False):
        super().__init__()
        self.config = config
        self.device = device
        
        self.self_attn = Qwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            rms_norm_eps=config.rms_norm_eps,
            rope_theta=config.rope_theta,
            max_position_embeddings=config.max_position_embeddings,
            device=device,
            skip_init=skip_init
        )
        
        self.mlp = Qwen3MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            device=device,
            skip_init=skip_init
        )
        
        self.input_layernorm = Qwen3RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps,
            device=device, skip_init=skip_init
        )
        self.post_attention_layernorm = Qwen3RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps,
            device=device, skip_init=skip_init
        )
        
        self._modules["self_attn"] = self.self_attn
        self._modules["mlp"] = self.mlp
        self._modules["input_layernorm"] = self.input_layernorm
        self._modules["post_attention_layernorm"] = self.post_attention_layernorm
    
    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        past_key_value: Optional[Tuple[Tensor, Tensor]] = None,
        use_cache: bool = False,
        cache_position: int = 0
    ) -> Tuple[Tensor, Optional[Tuple[Tensor, Tensor]]]:
        """Forward pass da camada decoder."""
        residual = hidden_states
        
        h = self.input_layernorm(hidden_states)
        h, past_kv = self.self_attn(
            h, attention_mask, position_ids, past_key_value, use_cache, cache_position
        )
        
        hidden_states = residual.add(h)
        
        residual = hidden_states
        h = self.post_attention_layernorm(hidden_states)
        h = self.mlp(h)
        
        hidden_states = residual.add(h)
        
        return hidden_states, past_kv


class Qwen3Model(Module):
    """Modelo Qwen3-0.6B base."""
    
    def __init__(self, config: Qwen3_0_6BConfig, device: str = "cpu",
                 skip_init: bool = False):
        super().__init__()
        self.config = config
        self.device = device
        
        self.embed_tokens = Embedding(
            config.vocab_size, config.hidden_size,
            device=device, skip_init=skip_init
        )
        
        self.layers: List[Qwen3DecoderLayer] = []
        for i in range(config.num_hidden_layers):
            layer = Qwen3DecoderLayer(config, device, skip_init)
            self.layers.append(layer)
            self._modules[f"layers.{i}"] = layer
        
        self.norm = Qwen3RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps,
            device=device, skip_init=skip_init
        )
        
        self._modules["embed_tokens"] = self.embed_tokens
        self._modules["norm"] = self.norm
        
        self._kv_cache_manager: Optional[KVCacheManager] = None
    
    def _init_kv_cache(self, batch_size: int, max_seq_len: int) -> KVCacheManager:
        """Inicializa KV cache manager."""
        self._kv_cache_manager = KVCacheManager(
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            num_layers=len(self.layers),
            num_kv_heads=self.config.num_key_value_heads,
            head_dim=self.config.head_dim,
            device=self.device
        )
        return self._kv_cache_manager
    
    def forward(
        self,
        input_ids: Tensor,
        past_key_values: Optional[List[Tuple[Tensor, Tensor]]] = None,
        use_cache: bool = False,
        cache_position: int = 0
    ) -> Tuple[Tensor, Optional[List[Tuple[Tensor, Tensor]]]]:
        """Forward pass do modelo."""
        h = self.embed_tokens(input_ids)
        
        if use_cache and past_key_values is None:
            past_key_values = [None] * len(self.layers)
        
        next_cache = past_key_values if use_cache else []
        
        for i, layer in enumerate(self.layers):
            past = past_key_values[i] if past_key_values else None
            h, pkv = layer(
                h, past_key_value=past, use_cache=use_cache,
                cache_position=cache_position
            )
            if use_cache:
                next_cache.append(pkv)
        
        return self.norm(h), next_cache


class Qwen3_0_6BModel(Module):
    """Modelo Qwen3-0.6B completo para geracao de texto."""
    
    def __init__(self, config: Qwen3_0_6BConfig, device: str = "cpu",
                 skip_init: bool = False):
        super().__init__()
        self.config = config
        self.device = device
        
        self.model = Qwen3Model(config, device, skip_init)
        
        self.tie_word_embeddings = config.tie_word_embeddings
        if self.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = Linear(
                config.hidden_size, config.vocab_size,
                bias=False, device=device, skip_init=skip_init
            )
        
        self.tokenizer = Qwen3Tokenizer(vocab_size=config.vocab_size)
        
        self._modules["model"] = self.model
        if self.lm_head:
            self._modules["lm_head"] = self.lm_head
        
        self._kv_cache_manager: Optional[KVCacheManager] = None
    
    def forward(
        self,
        input_ids: Tensor,
        past_key_values: Optional[List[Tuple[Tensor, Tensor]]] = None,
        use_cache: bool = False,
        cache_position: int = 0,
        **kwargs
    ) -> Tuple[Tensor, Optional[List[Tuple[Tensor, Tensor]]]]:
        """Forward pass do modelo."""
        h, pkv = self.model(input_ids, past_key_values, use_cache, cache_position)
        
        if self.tie_word_embeddings:
            logits = h.linear(self.model.embed_tokens.weight)
        else:
            logits = self.lm_head(h)
        
        return logits, pkv
    
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 10,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        do_sample: bool = False,
        **kwargs
    ) -> Tensor:
        """Gera tokens a partir de input."""
        batch_size = input_ids.shape[0]
        seq_len = input_ids.shape[1]
        max_seq_len = seq_len + max_new_tokens
        
        past_key_values = []
        for _ in range(self.config.num_hidden_layers):
            k_cache = Tensor(
                [batch_size, max_seq_len, self.config.num_key_value_heads, self.config.head_dim],
                device=self.device
            )
            k_cache.fill(0.0)
            v_cache = Tensor(
                [batch_size, max_seq_len, self.config.num_key_value_heads, self.config.head_dim],
                device=self.device
            )
            v_cache.fill(0.0)
            past_key_values.append((k_cache, v_cache))
        
        current_ids = input_ids
        
        for step in range(max_new_tokens):
            curr_seq_len = current_ids.shape[1]
            
            if step == 0:
                model_input = current_ids
                cache_position = 0
            else:
                start = [0, curr_seq_len - 1]
                shape = [batch_size, 1]
                model_input = current_ids.slice(start, shape)
                cache_position = curr_seq_len - 1
            
            logits, _ = self.forward(
                model_input, past_key_values=past_key_values,
                use_cache=True, cache_position=cache_position
            )
            
            vocab_size = logits.shape[2]
            start = [0, logits.shape[1] - 1, 0]
            shape = [batch_size, 1, vocab_size]
            last_token_logits = logits.slice(start, shape)
            
            if do_sample and temperature > 0:
                scaled = last_token_logits.scale(1.0 / temperature)
                probs = scaled.softmax(dim=-1)
                next_token = probs.argmax()
            else:
                next_token = last_token_logits.argmax()
            
            current_ids = cat_tensors([current_ids, next_token], axis=1)
        
        return current_ids
    
    def get_kv_cache_manager(self, batch_size: int, max_seq_len: int) -> KVCacheManager:
        """Obtem ou cria KV cache manager."""
        if self._kv_cache_manager is None:
            self._kv_cache_manager = self.model._init_kv_cache(batch_size, max_seq_len)
        return self._kv_cache_manager
    
    @property
    def num_parameters(self) -> int:
        """Numero total de parametros."""
        total = 0
        for name, param in self._parameters.items():
            total += param.size
        for module in self._modules.values():
            if hasattr(module, 'num_parameters'):
                total += module.num_parameters
            elif hasattr(module, '_parameters'):
                for param in module._parameters.values():
                    total += param.size
        return total


def cat_tensors(tensors: List[Tensor], axis: int = 0) -> Tensor:
    """Concatena tensores ao longo de um eixo."""
    if not tensors:
        raise ValueError("Cannot concatenate empty list of tensors")
    
    if len(tensors) == 1:
        return tensors[0]
    
    if axis == 1 and len(tensors[0].shape) == 2:
        result_data = []
        for i in range(tensors[0].shape[0]):
            row_data = []
            for t in tensors:
                row = t.to_list()
                if isinstance(row[0], list):
                    row_data.extend(row[i])
                else:
                    row_data.extend(row)
            result_data.append(row_data)
        
        new_shape = [tensors[0].shape[0], sum(t.shape[1] for t in tensors)]
        out = Tensor(new_shape, device=tensors[0].device)
        out.load(result_data)
        return out
    
    return tensors[0]


def create_qwen3_0_6b_model(
    config: Optional[Qwen3_0_6BConfig] = None,
    device: str = "cpu",
    skip_init: bool = False
) -> Qwen3_0_6BModel:
    """Factory function para criar modelo."""
    if config is None:
        config = Qwen3_0_6BConfig()
    return Qwen3_0_6BModel(config, device, skip_init)
