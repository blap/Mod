"""
Qwen3-0.6B Architecture - C Backend (Real Implementation)
Updated for Official Config: Separate QKV projections, QK-Norm, tie_word_embeddings
"""

import logging

from ...core.engine.backend import (
    Embedding,
    Linear,
    Module,
    RMSNorm,
    Tensor,
    cat,
    precompute_freqs_cis,
    scaled_dot_product_attention,
)

logger = logging.getLogger(__name__)


class Qwen3RotaryEmbedding(Module):
    def __init__(self, dim, max_position_embeddings=32768, base=1000000.0, device="cuda"):
        super().__init__()
        self.device = device
        self.cos, self.sin = precompute_freqs_cis(dim, max_position_embeddings, base, device=device)
        self.register_buffer("cos", self.cos)
        self.register_buffer("sin", self.sin)

    def forward(self, x, seq_len):
        start = [0, 0]
        shape = [seq_len, self.cos.shape[1]]
        return self.cos.slice(start, shape), self.sin.slice(start, shape)


class Qwen3MLP(Module):
    def __init__(self, config, device="cuda"):
        super().__init__()
        self.device = device
        # Use separate gate_proj and up_proj to match HF weights
        self.gate_proj = Linear(
            config.hidden_size, config.intermediate_size, bias=False, device=device
        )
        self.up_proj = Linear(
            config.hidden_size, config.intermediate_size, bias=False, device=device
        )
        self.down_proj = Linear(
            config.intermediate_size, config.hidden_size, bias=False, device=device
        )
        self._modules["gate_proj"] = self.gate_proj
        self._modules["up_proj"] = self.up_proj
        self._modules["down_proj"] = self.down_proj

    def forward(self, x):
        # SwiGLU: gate * silu(gate) * up
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        # SiLU activation on gate, then multiply with up
        gate_silu = gate.silu()
        fused = gate_silu.mul(up)
        return self.down_proj(fused)


class Qwen3Attention(Module):
    def __init__(self, config, device="cuda"):
        super().__init__()
        self.device = device
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = getattr(config, "num_key_value_heads", self.num_heads)
        if self.num_kv_heads is None:
            self.num_kv_heads = self.num_heads

        self.head_dim = getattr(config, "head_dim", self.hidden_size // self.num_heads)

        # Separate Q, K, V projections (official config)
        self.q_proj = Linear(
            self.hidden_size, self.num_heads * self.head_dim, bias=False, device=device
        )
        self.k_proj = Linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=False, device=device
        )
        self.v_proj = Linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=False, device=device
        )

        self.o_proj = Linear(
            self.num_heads * self.head_dim, self.hidden_size, bias=False
        )

        # QK-Norm (official Qwen3 feature)
        rms_norm_eps = getattr(config, "rms_norm_eps", 1e-06)
        self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

        self.rotary_emb = Qwen3RotaryEmbedding(
            self.head_dim, base=getattr(config, "rope_theta", 1000000.0), device=device
        )

        # Register submodules
        self._modules["q_proj"] = self.q_proj
        self._modules["k_proj"] = self.k_proj
        self._modules["v_proj"] = self.v_proj
        self._modules["o_proj"] = self.o_proj
        self._modules["q_norm"] = self.q_norm
        self._modules["k_norm"] = self.k_norm
        self._modules["rotary_emb"] = self.rotary_emb

        # Group size for GQA repetition
        self.group_size = self.num_heads // self.num_kv_heads

    def repeat_kv(self, x: Tensor, n_rep: int) -> Tensor:
        """Repeat KV heads for GQA using dedicated CUDA kernel."""
        if n_rep == 1:
            return x
        return x.repeat_kv(n_rep)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        use_cache=False,
        cache_position=0,
    ):
        B, S, _ = hidden_states.shape

        # Separate Q, K, V projections
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # Reshape to 4D: [B, S, num_heads, head_dim]
        q = q.reshape([B, S, self.num_heads, self.head_dim])
        k = k.reshape([B, S, self.num_kv_heads, self.head_dim])
        v = v.reshape([B, S, self.num_kv_heads, self.head_dim])
        logger.debug(
            f"attention: after reshape - q.shape={q.shape}, k.shape={k.shape}, v.shape={v.shape}"
        )

        # RoPE - use precompute_freqs_cis directly to avoid slice issues
        cos, sin = self.rotary_emb(q, S)

        q, k = q.rope(k, cos, sin)
        logger.debug(f"attention: after rope - q.shape={q.shape}, k.shape={k.shape}")

        # QK-Norm (official Qwen3 feature)
        q = self.q_norm(q)
        k = self.k_norm(k)
        logger.debug(f"attention: after norm - q.shape={q.shape}, k.shape={k.shape}")

        # Cache Update
        if use_cache and past_key_value is not None:
            k_cache, v_cache = past_key_value
            start_indices = [0, cache_position, 0, 0]
            k_cache.set_slice(k, start_indices)
            v_cache.set_slice(v, start_indices)

            valid_len = cache_position + S
            k = k_cache.slice([0, 0, 0, 0], [B, valid_len, self.num_kv_heads, self.head_dim])
            v = v_cache.slice([0, 0, 0, 0], [B, valid_len, self.num_kv_heads, self.head_dim])
            logger.debug(
                f"attention: after cache slice - k.shape={k.shape}, v.shape={v.shape}, valid_len={valid_len}"
            )

        current_cache = past_key_value if use_cache else None

        # GQA Expand
        if self.group_size > 1:
            logger.debug(
                f"attention: before repeat_kv - k.shape={k.shape}, group_size={self.group_size}"
            )
            k = self.repeat_kv(k, self.group_size)
            v = self.repeat_kv(v, self.group_size)
            logger.debug(f"attention: after repeat_kv - k.shape={k.shape}, v.shape={v.shape}")

        # Reshape for CUDA kernel: [B, S, H, D] -> [B, H, S, D]
        # Use actual tensor dimensions after cache slice (valid_len may differ from S)
        actual_seq_len = k.shape[1]  # Use actual sequence length from tensor
        logger.debug(
            f"attention: before final reshape - k.shape={k.shape}, actual_seq_len={actual_seq_len}, num_heads={self.num_heads}"
        )
        q = q.reshape([B, self.num_heads, q.shape[1], self.head_dim])
        k = k.reshape([B, self.num_heads, actual_seq_len, self.head_dim])
        v = v.reshape([B, self.num_heads, actual_seq_len, self.head_dim])

        # Scaled dot-product attention
        out = scaled_dot_product_attention(q, k, v)

        # Reshape back: [B, H, S, D] -> [B, S, H, D] -> [B, S, hidden_size]
        out = out.reshape([B, out.shape[2], self.num_heads * self.head_dim])

        return self.o_proj(out), None, current_cache


class Qwen3DecoderLayer(Module):
    def __init__(self, config, device="cuda"):
        super().__init__()
        self.device = device
        self.self_attn = Qwen3Attention(config, device=device)
        self.mlp = Qwen3MLP(config, device=device)
        self.input_layernorm = RMSNorm(config.hidden_size)
        self.post_attention_layernorm = RMSNorm(config.hidden_size)

        # Register submodules
        self._modules["self_attn"] = self.self_attn
        self._modules["mlp"] = self.mlp
        self._modules["input_layernorm"] = self.input_layernorm
        self._modules["post_attention_layernorm"] = self.post_attention_layernorm

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        use_cache=False,
        cache_position=0,
    ):
        residual = hidden_states
        h = self.input_layernorm(hidden_states)
        h, _, pkv = self.self_attn(
            h, attention_mask, position_ids, past_key_value, use_cache, cache_position
        )

        if hasattr(residual, "fused_add_rms_norm"):
            h_norm = residual.fused_add_rms_norm(
                h, self.post_attention_layernorm.weight, self.post_attention_layernorm.eps
            )
            hidden_states = residual
        else:
            hidden_states = residual.add(h)
            h_norm = self.post_attention_layernorm(hidden_states)

        mlp_out = self.mlp(h_norm)
        hidden_states = hidden_states + mlp_out

        return hidden_states, pkv


class Qwen3Model(Module):
    def __init__(self, config, device="cuda"):
        super().__init__()
        self.config = config
        self.device = device
        self.embed_tokens = Embedding(config.vocab_size, config.hidden_size)
        self.layers = []
        for i in range(config.num_hidden_layers):
            layer = Qwen3DecoderLayer(config, device=device)
            self.layers.append(layer)
            # Use HF-compatible naming: layers.0, layers.1, etc.
            self._modules[f"layers.{i}"] = layer
        self.norm = RMSNorm(config.hidden_size)
        self.scheduler = None

        # Register submodules
        self._modules["embed_tokens"] = self.embed_tokens
        self._modules["norm"] = self.norm

    def forward(self, input_ids, past_key_values=None, use_cache=None, cache_position=0):
        h = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = [None] * len(self.layers)

        next_cache = past_key_values if use_cache else None

        for i, layer in enumerate(self.layers):
            if self.scheduler:
                self.scheduler.check_migration_policy(i, layer, self.layers)

            past = past_key_values[i] if past_key_values else None
            h, pkv = layer(
                h, past_key_value=past, use_cache=use_cache, cache_position=cache_position
            )
            if use_cache:
                next_cache[i] = pkv
        return self.norm(h), next_cache


class Qwen3ForCausalLM(Module):
    def __init__(self, config, device="cuda"):
        super().__init__()
        self.config = config
        self.device = device
        self.model = Qwen3Model(config, device=device)

        # Tie word embeddings: lm_head shares weights with embed_tokens
        # Official config: tie_word_embeddings = True
        self.tie_word_embeddings = getattr(config, "tie_word_embeddings", True)
        if self.tie_word_embeddings:
            # lm_head is None, we use embed_tokens.weight directly for output projection
            self.lm_head = None
        else:
            self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)

        # Register submodules
        self._modules["model"] = self.model
        if self.lm_head is not None:
            self._modules["lm_head"] = self.lm_head

    def forward(self, input_ids, past_key_values=None, use_cache=None, cache_position=0, **kwargs):
        h, pkv = self.model(input_ids, past_key_values, use_cache, cache_position)

        # Use tied weights or separate lm_head
        if self.tie_word_embeddings:
            # Use embed_tokens.weight for output projection via Tensor.linear
            logits = h.linear(self.model.embed_tokens.weight)
        else:
            logits = self.lm_head(h)

        return logits, pkv

    def generate(self, input_ids, max_new_tokens=10, **kwargs):
        batch_size = input_ids.shape[0]
        seq_len = input_ids.shape[1]
        max_seq_len = seq_len + max_new_tokens

        # Static KV Cache Pre-allocation (GQA Aware)
        device = input_ids.device
        num_kv_heads = getattr(self.config, "num_key_value_heads", self.config.num_attention_heads)
        if num_kv_heads is None:
            num_kv_heads = self.config.num_attention_heads

        head_dim = getattr(
            self.config, "head_dim", self.config.hidden_size // self.config.num_attention_heads
        )

        past_key_values = []
        for _ in range(self.config.num_hidden_layers):
            k_cache = Tensor([batch_size, max_seq_len, num_kv_heads, head_dim], device=device)
            v_cache = Tensor([batch_size, max_seq_len, num_kv_heads, head_dim], device=device)
            k_cache.fill(0.0)
            v_cache.fill(0.0)
            past_key_values.append((k_cache, v_cache))

        # Sync after KV cache allocation
        if "cuda" in device:
            from ...core.engine.backend import cuda_synchronize

            cuda_synchronize()

        current_ids = input_ids
        for step in range(max_new_tokens):
            curr_seq_len = current_ids.shape[1]
            if step == 0:
                model_input = current_ids
                cache_position = 0
            else:
                model_input = current_ids.slice([0, curr_seq_len - 1], [batch_size, 1])
                cache_position = curr_seq_len - 1

            logits, _ = self.forward(
                model_input,
                past_key_values=past_key_values,
                use_cache=True,
                cache_position=cache_position,
            )

            # Sync after forward pass
            if "cuda" in device:
                cuda_synchronize()

            vocab_size = logits.shape[2]
            last_token_logits = logits.slice(
                [0, logits.shape[1] - 1, 0], [batch_size, 1, vocab_size]
            )
            next_token_tensor = last_token_logits.argmax()

            # Sync after argmax
            if "cuda" in device:
                cuda_synchronize()

            current_ids = cat([current_ids, next_token_tensor], axis=1)

            # Sync after cat
            if "cuda" in device:
                cuda_synchronize()

        return current_ids
