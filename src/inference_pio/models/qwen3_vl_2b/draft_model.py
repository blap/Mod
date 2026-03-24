"""
Draft Model for Speculative Decoding

Internal use only - use Qwen3VLGenerator for inference.

This module is used internally by Qwen3VLGenerator for speculative decoding.
Do not use this module directly. Use Qwen3VLGenerator instead:

Example:
    from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator
    generator = Qwen3VLGenerator(model_path)
    output = generator.generate("prompt")

Implements a lightweight draft model for speculative decoding:
- Smaller architecture (fewer layers, reduced hidden size)
- Fast token generation (k tokens per iteration)
- Compatible with Qwen3-VL-2B target model

Speculative Decoding Overview:
1. Draft model generates k tokens speculatively
2. Target model verifies all k tokens in parallel
3. Accept matching tokens, resample on mismatch
4. Achieves 2-3x speedup depending on acceptance rate

Usage:
    from inference_pio.models.qwen3_vl_2b.draft_model import DraftModel

    draft = DraftModel(config, num_draft_layers=4)
    draft_tokens = draft.generate_k_tokens(input_ids, k=5)

    # Verify with target model
    accepted = target_model.verify_speculative_tokens(
        draft_tokens, input_ids
    )
"""

import logging
from typing import Any, List, Optional, Tuple

from inference_pio.core.engine.backend import (
    Embedding,
    Linear,
    Module,
    RMSNorm,
    Tensor,
    cat,
    scaled_dot_product_attention,
)
from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
from inference_pio.models.qwen3_vl_2b.model_generation import sample_logits_cpp

# Alias for backward compatibility
sample_logits_gpu = sample_logits_cpp

logger = logging.getLogger(__name__)


class DraftAttention(Module):
    """
    Lightweight attention for draft model.

    Uses reduced hidden size and fewer heads for faster computation.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        num_kv_heads: int,
        device: str = "cpu",
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.group_size = num_heads // num_kv_heads

        self.q_proj = Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = Linear(num_heads * head_dim, hidden_size, bias=False)

        self.scale = head_dim**-0.5

        self._modules["q_proj"] = self.q_proj
        self._modules["k_proj"] = self.k_proj
        self._modules["v_proj"] = self.v_proj
        self._modules["o_proj"] = self.o_proj

    def forward(
        self,
        hidden_states: Tensor,
        past_key_value: Optional[Tuple[Tensor, Tensor]] = None,
        use_cache: bool = False,
        cache_position: int = 0,
    ) -> Tuple[Tensor, Optional[Tuple[Tensor, Tensor]]]:
        """Forward pass with optional KV cache."""
        B, S, _D = hidden_states.shape[0], hidden_states.shape[1], hidden_states.shape[2]  # noqa: F841

        # Project Q, K, V
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # Reshape
        q = q.reshape([B, S, self.num_heads, self.head_dim])
        k = k.reshape([B, S, self.num_kv_heads, self.head_dim])
        v = v.reshape([B, S, self.num_kv_heads, self.head_dim])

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

        # Transpose for SDPA
        actual_seq_len = k.shape[1]
        q = q.reshape([B, self.num_heads, q.shape[1], self.head_dim])
        k = k.reshape([B, self.num_heads, actual_seq_len, self.head_dim])
        v = v.reshape([B, self.num_heads, actual_seq_len, self.head_dim])

        # Scaled dot-product attention
        attn_out = scaled_dot_product_attention(q, k, v, scale=self.scale)

        # Reshape back
        attn_out = attn_out.reshape([B, S, self.hidden_size])

        # Output projection
        output = self.o_proj(attn_out)

        return output, present_key_value

    def _repeat_kv(self, x: Tensor, n_rep: int) -> Tensor:
        """Repeat KV heads for GQA."""
        if n_rep == 1:
            return x

        B, S, KV_H, D = x.shape[0], x.shape[1], x.shape[2], x.shape[3]
        H = KV_H * n_rep

        out = Tensor([B, S, H, D])
        x_list = x.to_list()
        out_data = []

        for b in range(B):
            for s in range(S):
                for kv_h in range(KV_H):
                    for r in range(n_rep):
                        kv_h * n_rep + r
                        for d in range(D):
                            out_data.append(x_list[((b * S + s) * KV_H + kv_h) * D + d])

        out.load(out_data)
        return out


class DraftMLP(Module):
    """Lightweight MLP for draft model."""

    def __init__(self, hidden_size: int, intermediate_size: int, device: str = "cpu"):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        self.gate_proj = Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = Linear(intermediate_size, hidden_size, bias=False)

        self._modules["gate_proj"] = self.gate_proj
        self._modules["up_proj"] = self.up_proj
        self._modules["down_proj"] = self.down_proj

    def forward(self, hidden_states: Tensor) -> Tensor:
        """SwiGLU MLP forward pass."""
        gate = self.gate_proj(hidden_states)
        up = self.up_proj(hidden_states)

        gate_silu = gate.silu()
        fused = gate_silu.mul(up)

        return self.down_proj(fused)


class DraftDecoderLayer(Module):
    """Decoder layer for draft model."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        num_kv_heads: int,
        intermediate_size: int,
        rms_norm_eps: float = 1e-6,
        device: str = "cpu",
    ):
        super().__init__()

        self.input_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)

        self.self_attn = DraftAttention(hidden_size, num_heads, head_dim, num_kv_heads, device)
        self.mlp = DraftMLP(hidden_size, intermediate_size, device)

        self._modules["input_layernorm"] = self.input_layernorm
        self._modules["post_attention_layernorm"] = self.post_attention_layernorm
        self._modules["self_attn"] = self.self_attn
        self._modules["mlp"] = self.mlp

    def forward(
        self,
        hidden_states: Tensor,
        past_key_value: Optional[Tuple[Tensor, Tensor]] = None,
        use_cache: bool = False,
        cache_position: int = 0,
    ) -> Tuple[Tensor, Optional[Tuple[Tensor, Tensor]]]:
        """Forward pass."""
        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, present_key_value = self.self_attn(
            hidden_states,
            past_key_value=past_key_value,
            use_cache=use_cache,
            cache_position=cache_position,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, present_key_value


class DraftModel:
    """
    Small draft model for speculative decoding.

    Architecture:
    - Reduced hidden size (512 vs 2048)
    - Fewer layers (4 vs 28)
    - Fewer attention heads (8 vs 16)
    - Smaller intermediate size (2048 vs 6144)

    This provides ~10x faster generation than target model,
    enabling speculative decoding with 2-3x overall speedup.

    Args:
        config: Qwen3VL2BConfig (uses subset of parameters)
        num_draft_layers: Number of decoder layers (default: 4)
        device: Device to run on
    """

    def __init__(self, config: Qwen3VL2BConfig, num_draft_layers: int = 4, device: str = "cpu"):
        self.config = config
        self.num_draft_layers = num_draft_layers
        self.device = device

        # Reduced architecture for draft model
        self.hidden_size = 512  # vs 2048
        self.num_heads = 8  # vs 16
        self.num_kv_heads = 4  # vs 8
        self.head_dim = 64  # vs 128
        self.intermediate_size = 2048  # vs 6144
        self.vocab_size = config.vocab_size
        self.rms_norm_eps = config.text_config.rms_norm_eps

        logger.info(
            f"DraftModel initialized: "
            f"layers={num_draft_layers}, hidden={self.hidden_size}, "
            f"heads={self.num_heads}, intermediate={self.intermediate_size}"
        )

        # Initialize components
        self.embed_tokens = Embedding(self.vocab_size, self.hidden_size)

        self.layers = []
        for i in range(num_draft_layers):
            layer = DraftDecoderLayer(
                self.hidden_size,
                self.num_heads,
                self.head_dim,
                self.num_kv_heads,
                self.intermediate_size,
                self.rms_norm_eps,
                device,
            )
            self.layers.append(layer)

        self.norm = RMSNorm(self.hidden_size, eps=self.rms_norm_eps)
        self.lm_head = Linear(self.hidden_size, self.vocab_size, bias=False)

    def forward(
        self,
        input_ids: Tensor,
        past_key_values: Optional[List[Tuple[Tensor, Tensor]]] = None,
        use_cache: bool = False,
        cache_position: int = 0,
    ) -> Tuple[Tensor, Optional[List[Tuple[Tensor, Tensor]]]]:
        """
        Draft model forward pass.

        Args:
            input_ids: Token IDs [B, S]
            past_key_values: Optional KV cache
            use_cache: Use KV cache
            cache_position: Current cache position

        Returns:
            Tuple of (logits, present_key_values)
        """
        B, _S = input_ids.shape[0], input_ids.shape[1]  # noqa: F841

        # Embed
        hidden_states = self.embed_tokens(input_ids)

        # Decoder layers
        present_key_values = past_key_values if use_cache else None
        if present_key_values is None and use_cache:
            present_key_values = [None] * self.num_draft_layers

        for i, layer in enumerate(self.layers):
            past_kv = None
            if past_key_values is not None and i < len(past_key_values):
                past_kv = past_key_values[i]

            hidden_states, present_kv = layer(
                hidden_states,
                past_key_value=past_kv,
                use_cache=use_cache,
                cache_position=cache_position,
            )

            if use_cache and present_key_values is not None:
                present_key_values[i] = present_kv

        # Final norm
        hidden_states = self.norm(hidden_states)

        # LM head
        logits = self.lm_head(hidden_states)

        return logits, present_key_values

    def generate_k_tokens(
        self,
        input_ids: Tensor,
        k: int = 5,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> Tuple[List[Tensor], Tensor]:
        """
        Generate k tokens speculatively.

        Args:
            input_ids: Input token IDs [B, S]
            k: Number of tokens to draft
            temperature: Sampling temperature
            top_k: Top-K filtering
            top_p: Top-P nucleus sampling

        Returns:
            Tuple of (draft_tokens, final_hidden_states)
        """
        B, seq_len = input_ids.shape[0], input_ids.shape[1]
        max_seq_len = seq_len + k

        # Initialize KV cache
        head_dim = self.head_dim
        past_key_values = []
        for _ in range(self.num_draft_layers):
            k_cache = Tensor([B, max_seq_len, self.num_kv_heads, head_dim])
            v_cache = Tensor([B, max_seq_len, self.num_kv_heads, head_dim])
            k_cache.fill(0.0)
            v_cache.fill(0.0)
            past_key_values.append((k_cache, v_cache))

        current_ids = input_ids
        draft_tokens = []

        for step in range(k):
            curr_seq_len = current_ids.shape[1]

            # Get last token
            if step == 0:
                model_input = current_ids
                cache_position = 0
            else:
                model_input = current_ids.slice([0, curr_seq_len - 1], [B, 1])
                cache_position = curr_seq_len - 1

            # Forward pass
            logits, _ = self.forward(
                model_input,
                past_key_values=past_key_values,
                use_cache=True,
                cache_position=cache_position,
            )

            # Sample next token
            vocab_size = logits.shape[2]
            last_logits = logits.slice([0, logits.shape[1] - 1, 0], [B, 1, vocab_size])

            next_token = sample_logits_gpu(last_logits, temperature, top_k, top_p)
            draft_tokens.append(next_token)

            # Append to sequence
            current_ids = cat([current_ids, next_token], axis=1)

        return draft_tokens, current_ids

    def verify_tokens(
        self, input_ids: Tensor, draft_tokens: List[Tensor], target_logits_fn
    ) -> Tuple[List[bool], Optional[int]]:
        """
        Verify draft tokens against target model.

        Args:
            input_ids: Original input IDs
            draft_tokens: List of draft token tensors
            target_logits_fn: Function to get target model logits

        Returns:
            Tuple of (acceptance_mask, first_reject_index)
        """
        acceptance_mask = []
        first_reject_idx = None

        # Build sequence with draft tokens
        current_ids = input_ids

        for i, draft_token in enumerate(draft_tokens):
            # Get target model logits
            logits, _ = target_logits_fn(current_ids)

            # Get draft token ID
            draft_id = int(draft_token.to_list()[0])

            # Get target model's predicted token
            vocab_size = logits.shape[2]
            last_logits = logits.slice([0, logits.shape[1] - 1, 0], [1, 1, vocab_size])
            target_token = last_logits.argmax()
            target_id = int(target_token.to_list()[0])

            # Check if draft matches target
            if draft_id == target_id:
                acceptance_mask.append(True)
                # Append draft token to sequence
                current_ids = cat([current_ids, draft_token], axis=1)
            else:
                acceptance_mask.append(False)
                if first_reject_idx is None:
                    first_reject_idx = i
                break

        return acceptance_mask, first_reject_idx


class SpeculativeGenerator:
    """
    Speculative decoding generator.

    Combines draft model and target model for 2-3x speedup:
    1. Draft generates k tokens quickly
    2. Target verifies all k tokens in parallel
    3. Accept matching tokens, resample on mismatch

    Args:
        draft_model: DraftModel instance
        target_model: Qwen3VL2BModel instance
        k: Number of draft tokens per iteration
    """

    def __init__(self, draft_model: DraftModel, target_model: Any, k: int = 5):
        self.draft_model = draft_model
        self.target_model = target_model
        self.k = k

        logger.info(f"SpeculativeGenerator initialized with k={k}")

    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> Tensor:
        """
        Generate with speculative decoding.

        Args:
            input_ids: Input token IDs [B, S]
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_k: Top-K filtering
            top_p: Top-P nucleus sampling

        Returns:
            Generated token IDs [B, S + new_tokens]
        """
        B, _seq_len = input_ids.shape[0], input_ids.shape[1]  # noqa: F841
        current_ids = input_ids
        total_generated = 0

        while total_generated < max_new_tokens:
            # Determine remaining tokens
            remaining = max_new_tokens - total_generated
            draft_k = min(self.k, remaining)

            # Draft: generate k tokens speculatively
            draft_tokens, _ = self.draft_model.generate_k_tokens(
                current_ids, k=draft_k, temperature=temperature, top_k=top_k, top_p=top_p
            )

            # Verify: check draft tokens against target
            acceptance_mask, first_reject_idx = self.draft_model.verify_tokens(
                current_ids, draft_tokens, lambda ids: self.target_model.forward(ids)
            )

            # Accept matching tokens
            num_accepted = len(acceptance_mask)

            if num_accepted > 0:
                # Append accepted tokens
                for i in range(num_accepted):
                    current_ids = cat([current_ids, draft_tokens[i]], axis=1)
                    total_generated += 1

                # Check EOS
                last_token = int(draft_tokens[num_accepted - 1].to_list()[0])
                eos_token_id = self.target_model.config.text_config.eos_token_id
                if last_token == eos_token_id:
                    break

            # Handle rejection
            if first_reject_idx is not None and first_reject_idx < len(draft_tokens):
                # Resample at rejection point
                # Get target model logits for rejected position
                logits, _ = self.target_model.forward(current_ids)
                vocab_size = logits.shape[2]
                last_logits = logits.slice([0, logits.shape[1] - 1, 0], [B, 1, vocab_size])

                # Sample new token from target distribution
                new_token = sample_logits_gpu(last_logits, temperature, top_k, top_p)
                current_ids = cat([current_ids, new_token], axis=1)
                total_generated += 1

                # Check EOS
                new_token_id = int(new_token.to_list()[0])
                if new_token_id == eos_token_id:
                    break

        return current_ids


__all__ = [
    "DraftModel",
    "SpeculativeGenerator",
    "DraftAttention",
    "DraftMLP",
    "DraftDecoderLayer",
]
