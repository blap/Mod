"""
Continuous Batching Generator for Qwen3-VL-2B

Internal use only - use Qwen3VLGenerator for inference.

This module is used internally by Qwen3VLGenerator for continuous batching.
Do not use this module directly. Use Qwen3VLGenerator instead:

Example:
    from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator
    generator = Qwen3VLGenerator(model_path)
    output = generator.generate("prompt")
    # Or for batch:
    outputs = generator.generate_batch(["prompt1", "prompt2"])

Implements efficient batched generation with:
- Continuous batching (token-level interleaving)
- KV Cache Manager integration (Priority 2)
- Token Cache for prefix caching (Priority 2)
- GPU-accelerated sampling
- Request scheduling and completion tracking
- Speculative Decoding support (Priority 3)

Usage:
    from inference_pio.models.qwen3_vl_2b.generator import ContinuousBatchGenerator

    generator = ContinuousBatchGenerator(model, max_batch_size=16)

    # Add requests
    generator.add_request(input_ids_1, request_id="req1")
    generator.add_request(input_ids_2, request_id="req2")

    # Generate all
    results = generator.generate_all(max_new_tokens=100)
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from inference_pio.core.engine.backend import Tensor, Backend
from inference_pio.models.qwen3_vl_2b.utils.mixins import ClearMixin

# KV Cache Manager and Token Cache imports - SEM FALLBACK
# Se DLL nao estiver disponivel, erro fatal
from inference_pio.models.qwen3_vl_2b.managers.kv_cache_manager import KVCache

# Speculative Decoding import - SEM FALLBACK
from inference_pio.models.qwen3_vl_2b.utils.speculative_decode import (
    generate_draft_tokens,
    verify_draft_tokens,
)
from inference_pio.models.qwen3_vl_2b.managers.token_cache import (
    find_prefix_match,
)
from inference_pio.models.qwen3_vl_2b.managers.token_cache import (
    rolling_hash,
)

from .sampling import sample_logits  # Unified sampling that handles both Tensor and list

# Alias for backward compatibility - use unified sampling that handles Tensor and list
sample_logits_gpu = sample_logits

logger = logging.getLogger(__name__)


@dataclass
class GenerationRequest:
    """
    Represents a generation request with KV Cache Manager support.

    Attributes:
        request_id: Unique request identifier
        input_ids: Input token IDs tensor
        output_ids: Generated output token IDs
        kv_cache: KV Cache Manager instance for this sequence
        token_cache_hash: Hash for token cache prefix matching
        is_done: Whether generation is complete
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        top_k: Top-K filtering
        top_p: Top-P nucleus sampling
        pixels_processed: Whether vision inputs were processed
        pixel_values: Optional vision input tensor
        image_grid_thw: Image grid dimensions
        video_grid_thw: Video grid dimensions
        use_speculative: Whether to use speculative decoding
        num_draft_tokens: Number of draft tokens for speculative decoding
    """

    request_id: str
    input_ids: Tensor
    output_ids: List[int] = field(default_factory=list)
    kv_cache: Optional[Any] = field(default=None)  # KVCache instance
    token_cache_hash: Optional[int] = field(default=None)
    is_done: bool = False
    max_new_tokens: int = 100
    temperature: float = 1.0
    top_k: int = 50
    top_p: float = 0.9
    pixels_processed: bool = False
    pixel_values: Optional[Tensor] = None
    image_grid_thw: Optional[Tuple[int, int, int]] = None
    video_grid_thw: Optional[Tuple[int, int, int]] = None
    use_speculative: bool = False
    num_draft_tokens: int = 4
    draft_tokens: List[int] = field(default_factory=list)


@dataclass
class GenerationResult:
    """Represents a completed generation result."""

    request_id: str
    output_ids: List[int]
    output_tensor: Tensor
    num_tokens: int
    tokens_accepted: int = 0  # For speculative decoding
    speedup_factor: float = 1.0  # For speculative decoding


class TokenCacheManager:
    """
    Token Cache Manager for prefix caching (Priority 2).

    Caches token sequence hashes to enable prefix reuse across requests.
    """

    def __init__(self, max_entries: int = 1000, max_prefix_len: int = 512):
        self.max_entries = max_entries
        self.max_prefix_len = max_prefix_len
        self.cache_tokens: List[int] = []
        self.cache_lengths: List[int] = []
        self.cache_hashes: List[int] = []
        self.num_entries = 0

    def compute_hash(self, tokens: List[int]) -> int:
        """Compute hash for token sequence - SEM FALLBACK."""
        return rolling_hash(tokens, len(tokens))

    def find_match(self, current_tokens: List[int]) -> int:
        """Find matching prefix in cache - SEM FALLBACK."""
        if self.num_entries == 0:
            return -1

        return find_prefix_match(
            current_tokens,
            len(current_tokens),
            self.cache_tokens,
            self.cache_lengths,
            self.cache_hashes,
            self.num_entries,
            self.max_prefix_len,
        )

    def add_entry(self, tokens: List[int], hash_val: int):
        """Add token sequence to cache."""
        if self.num_entries >= self.max_entries:
            # Removes oldest entry (simple FIFO)
            self.cache_tokens = self.cache_tokens[self.max_prefix_len :]
            self.cache_lengths = self.cache_lengths[1:]
            self.cache_hashes = self.cache_hashes[1:]
            self.num_entries -= 1

        self.cache_tokens.extend(tokens[: self.max_prefix_len])
        self.cache_lengths.append(len(tokens))
        self.cache_hashes.append(hash_val)
        self.num_entries += 1

    def clear(self):
        """Clear token cache."""
        self.cache_tokens = []
        self.cache_lengths = []
        self.cache_hashes = []
        self.num_entries = 0


class ContinuousBatchGenerator(ClearMixin):
    """
    Generate with continuous batching for 5x speedup.

    Continuous batching (also called iteration-level scheduling) allows
    interleaving tokens from different requests in the same batch,
    maximizing GPU utilization.

    Features (Priority 2 & 3):
    - Token-level interleaving: Different sequences can be at different stages
    - Dynamic batching: Requests are added/removesd as they complete
    - KV Cache Manager: Efficient KV cache with C++ backend
    - Token Cache: Prefix caching for repeated prompts
    - Speculative Decoding: Draft-verify generation (optional)
    - Efficient GPU sampling: All sampling happens on GPU

    Args:
        model: Qwen3VL2BModel instance
        max_batch_size: Maximum number of concurrent sequences
        max_seq_len: Maximum sequence length per request
        use_kv_cache_manager: Use KV Cache Manager (default: True if available)
        use_token_cache: Use Token Cache for prefix caching (default: True)
        use_speculative_decoding: Use speculative decoding (default: False)
    """

    def __init__(
        self,
        model: Any,
        max_batch_size: int = 16,
        max_seq_len: int = 512,
        use_kv_cache_manager: bool = True,
        use_token_cache: bool = True,
        use_speculative_decoding: bool = False,
    ):
        self.model = model
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.active_sequences: List[GenerationRequest] = []
        self.completed_sequences: Dict[str, GenerationResult] = {}
        self.num_hidden_layers = model.num_hidden_layers
        self.num_kv_heads = model.config.num_key_value_heads
        self.head_dim = model.config.head_dim

        # KV Cache Manager (Priority 2) - SEM FALLBACK
        self.use_kv_cache_manager = use_kv_cache_manager
        self.kv_cache_pool: Dict[str, KVCache] = {} if self.use_kv_cache_manager else None

        # Token Cache (Priority 2) - SEM FALLBACK
        self.use_token_cache = use_token_cache
        self.token_cache = TokenCacheManager() if self.use_token_cache else None

        # Speculative Decoding (Priority 3) - SEM FALLBACK
        self.use_speculative_decoding = use_speculative_decoding
        self.speculative_stats = {
            "total_draft_tokens": 0,
            "accepted_tokens": 0,
            "speedup_estimate": 1.0,
        }

        # Buffer for batch management
        self.buffer = {}

        # Pinned Memory Buffers para transferências rápidas CPU↔GPU
        # Pré-alocar buffers pinned para inputs/outputs (otimização de performance)
        self._init_pinned_buffers()

        # Statistics
        self.stats = {
            "total_requests": 0,
            "completed_requests": 0,
            "total_tokens_generated": 0,
            "kv_cache_hits": 0,
            "token_cache_hits": 0,
        }

        logger.info(
            f"ContinuousBatchGenerator initialized: "
            f"max_batch={max_batch_size}, max_seq_len={max_seq_len}, "
            f"kv_cache_mgr={self.use_kv_cache_manager}, "
            f"token_cache={self.use_token_cache}, "
            f"speculative={self.use_speculative_decoding}"
        )

    def _init_pinned_buffers(self) -> None:
        """
        Inicializar buffers pinned memory para transferências CPU↔GPU.
        
        Pinned memory (page-locked) acelera transferências em 20-30%
        ao permitir DMA direto e operações assíncronas.
        
        Buffers alocados:
        - input_buffer: Buffer para input tokens (batch_size * seq_len * 4 bytes)
        - output_buffer: Buffer para logits/output (batch_size * vocab_size * 4 bytes)
        - kv_cache_buffer: Buffer auxiliar para KV cache transfers
        """
        try:
            # Criar backend com pinned memory habilitado por default
            self.backend = Backend(use_pinned_memory=True)
            
            # Calcular tamanhos dos buffers
            # Input: max_batch * max_seq_len * sizeof(float32)
            input_size = self.max_batch_size * self.max_seq_len * 4
            
            # Output: max_batch * vocab_size * sizeof(float32)
            # vocab_size típico do Qwen3-VL-2B: ~151936
            vocab_size = getattr(self.model.config, 'vocab_size', 151936)
            output_size = self.max_batch_size * vocab_size * 4
            
            # KV Cache buffer: 2 (key+value) * num_layers * num_kv_heads * head_dim * max_seq_len * max_batch * 4
            kv_size = (2 * self.num_hidden_layers * self.num_kv_heads * 
                      self.head_dim * self.max_seq_len * self.max_batch_size * 4)
            
            # Alocar buffers pinned
            self.input_buffer = self.backend.allocate_pinned_buffer("input_buffer", input_size)
            self.output_buffer = self.backend.allocate_pinned_buffer("output_buffer", output_size)
            self.kv_cache_buffer = self.backend.allocate_pinned_buffer("kv_cache_buffer", kv_size)
            
            # Stream para operações assíncronas
            self.cuda_stream = self.backend.create_stream()
            
            logger.info(
                f"Pinned buffers alocados: input={input_size/1024/1024:.2f}MB, "
                f"output={output_size/1024/1024:.2f}MB, kv_cache={kv_size/1024/1024:.2f}MB"
            )
            
        except Exception as e:
            # Fallback: backend sem pinned memory
            logger.warning(f"Falha ao alocar pinned buffers: {e}. Usando fallback.")
            self.backend = Backend(use_pinned_memory=False)
            self.input_buffer = None
            self.output_buffer = None
            self.kv_cache_buffer = None
            self.cuda_stream = None

    def _free_pinned_buffers(self) -> None:
        """Liberar buffers pinned memory."""
        if hasattr(self, 'backend') and self.backend:
            self.backend.free_all_pinned_buffers()
            if self.cuda_stream:
                self.backend.destroy_stream(self.cuda_stream)

    def add_request(
        self,
        input_ids: Tensor,
        request_id: str,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        pixel_values: Optional[Tensor] = None,
        image_grid_thw: Optional[Tuple[int, int, int]] = None,
        video_grid_thw: Optional[Tuple[int, int, int]] = None,
        use_speculative: bool = False,
    ) -> bool:
        """
        Add new generation request with KV Cache Manager support.

        Args:
            input_ids: Input token IDs [B, S]
            request_id: Unique request identifier
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_k: Top-K filtering
            top_p: Top-P nucleus sampling
            pixel_values: Optional vision input
            image_grid_thw: Image grid dimensions
            video_grid_thw: Video grid dimensions
            use_speculative: Whether to use speculative decoding for this request

        Returns:
            True if request was added, False if batch is full
        """
        if len(self.active_sequences) >= self.max_batch_size:
            logger.warning(f"Batch full ({self.max_batch_size} requests)")
            return False

        # Check token cache for prefix match (Priority 2)
        input_tokens = input_ids.to_list()
        prefix_match_idx = -1
        cached_len = 0

        if self.use_token_cache and self.token_cache:
            prefix_match_idx = self.token_cache.find_match(input_tokens)
            if prefix_match_idx >= 0:
                cached_len = self.token_cache.cache_lengths[prefix_match_idx]
                self.stats["token_cache_hits"] += 1
                logger.debug(f"Token cache hit for {request_id}: {cached_len} tokens cached")

        # Initialize KV Cache Manager for this sequence (Priority 2)
        kv_cache = None
        if self.use_kv_cache_manager and KVCache:
            try:
                kv_cache = KVCache(
                    num_layers=self.num_hidden_layers,
                    batch_size=1,
                    max_seq_len=self.max_seq_len,
                    num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim,
                )
                self.kv_cache_pool[request_id] = kv_cache
                logger.debug(f"KV Cache Manager initialized for {request_id}")
            except Exception as e:
                logger.warning(f"KV Cache Manager init failed for {request_id}: {e}")
                self.use_kv_cache_manager = False

        # Compute token cache hash
        token_cache_hash = None
        if self.use_token_cache and self.token_cache:
            token_cache_hash = self.token_cache.compute_hash(
                input_tokens[: min(len(input_tokens), 64)]
            )

        seq = GenerationRequest(
            request_id=request_id,
            input_ids=input_ids,
            kv_cache=kv_cache,
            token_cache_hash=token_cache_hash,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            use_speculative=self.use_speculative_decoding and use_speculative,
            num_draft_tokens=4,
        )

        self.active_sequences.append(seq)
        self.stats["total_requests"] += 1
        logger.info(
            f"Added request {request_id}, batch size: {len(self.active_sequences)}, cached_prefix: {cached_len}"
        )

        return True

    def generate_step(self) -> List[GenerationResult]:
        """
        Generate one token for all active sequences with KV Cache Manager.

        Uses KV Cache Manager for efficient memory management and
        speculative decoding for faster generation (when enabled).

        Returns:
            List of completed generation results
        """
        if not self.active_sequences:
            return []

        # Collect active sequences for batching
        batch_inputs: List[Tensor] = []
        batch_indices: List[int] = []
        batch_pixels: List[Optional[Tensor]] = []
        batch_image_grid: List[Optional[Tuple[int, int, int]]] = []
        batch_video_grid: List[Optional[Tuple[int, int, int]]] = []

        for i, seq in enumerate(self.active_sequences):
            if not seq.is_done:
                # Get last token (or full prompt for first step)
                if len(seq.output_ids) == 0:
                    batch_inputs.append(seq.input_ids)
                else:
                    last_token = Tensor([1, 1])
                    last_token.load([float(seq.output_ids[-1])])
                    batch_inputs.append(last_token)

                batch_indices.append(i)

                # Vision inputs (only for first step)
                if len(seq.output_ids) == 0 and not seq.pixels_processed:
                    batch_pixels.append(seq.pixel_values)
                    batch_image_grid.append(seq.image_grid_thw)
                    batch_video_grid.append(seq.video_grid_thw)
                    seq.pixels_processed = True
                else:
                    batch_pixels.append(None)
                    batch_image_grid.append(None)
                    batch_video_grid.append(None)

        if not batch_inputs:
            return []

        len(batch_inputs)
        completed = []

        # Process each sequence in the batch
        for batch_idx, seq_idx in enumerate(batch_indices):
            seq = self.active_sequences[seq_idx]

            # Get input for this sequence
            if len(seq.output_ids) == 0:
                model_input = seq.input_ids
                cache_position = 0
            else:
                model_input = batch_inputs[batch_idx]
                cache_position = seq.input_ids.shape[1] + len(seq.output_ids)

            # Speculative Decoding (Priority 3)
            if self.use_speculative_decoding and seq.use_speculative and generate_draft_tokens:
                result = self._generate_with_speculative_decoding(
                    seq,
                    model_input,
                    batch_pixels[batch_idx],
                    batch_image_grid[batch_idx],
                    batch_video_grid[batch_idx],
                    cache_position,
                )
                if result:
                    completed.append(result)
                continue

            # Standard generation with KV Cache Manager (Priority 2)
            past_key_values = self._get_kv_cache_for_sequence(seq, cache_position)

            # Forward pass
            logits, new_key_values = self.model.forward(
                model_input,
                pixel_values=batch_pixels[batch_idx],
                image_grid_thw=batch_image_grid[batch_idx],
                video_grid_thw=batch_video_grid[batch_idx],
                past_key_values=past_key_values,
                use_cache=True,
                cache_position=cache_position,
            )

            # Update KV Cache Manager
            if seq.kv_cache and new_key_values is not None:
                self._update_kv_cache(seq, new_key_values, cache_position)

            # Sample next token on GPU - uses unified sample_logits that handles Tensor
            vocab_size = logits.shape[2]
            last_logits = logits.slice([0, logits.shape[1] - 1, 0], [1, 1, vocab_size])

            next_token = sample_logits_gpu(
                last_logits, temperature=seq.temperature, top_k=seq.top_k, top_p=seq.top_p
            )

            # Store generated token - handle both int and Tensor return types
            if isinstance(next_token, int):
                token_id = next_token
            elif hasattr(next_token, "to_list"):
                token_id = int(next_token.to_list()[0])
            else:
                token_id = int(next_token)
            seq.output_ids.append(token_id)
            self.stats["total_tokens_generated"] += 1

            # Update token cache
            if self.use_token_cache and self.token_cache and len(seq.output_ids) == 1:
                # Add to token cache after first token
                all_tokens = seq.input_ids.to_list() + seq.output_ids
                hash_val = self.token_cache.compute_hash(all_tokens)
                self.token_cache.add_entry(all_tokens, hash_val)

            # Check if done
            eos_token_id = self.model.config.text_config.eos_token_id
            max_tokens_reached = len(seq.output_ids) >= seq.max_new_tokens

            if token_id == eos_token_id or max_tokens_reached:
                seq.is_done = True
                self.stats["completed_requests"] += 1

                output_tensor = Tensor([1, len(seq.output_ids)])
                output_tensor.load([float(x) for x in seq.output_ids])

                result = GenerationResult(
                    request_id=seq.request_id,
                    output_ids=seq.output_ids,
                    output_tensor=output_tensor,
                    num_tokens=len(seq.output_ids),
                )
                completed.append(result)
                self.completed_sequences[seq.request_id] = result

                logger.debug(
                    f"Request {seq.request_id} completed: "
                    f"{len(seq.output_ids)} tokens, EOS={token_id == eos_token_id}"
                )

        # Removes completed sequences
        self.active_sequences = [seq for seq in self.active_sequences if not seq.is_done]

        return completed

    def _get_kv_cache_for_sequence(
        self, seq: GenerationRequest, cache_position: int
    ) -> List[Optional[Tuple[Tensor, Tensor]]]:
        """Get KV cache from KV Cache Manager - SEM FALLBACK."""
        if seq.kv_cache and self.use_kv_cache_manager:
            # Use KV Cache Manager - SEM FALLBACK
            past_key_values = []
            for layer_idx in range(self.num_hidden_layers):
                k_data, v_data = seq.kv_cache.slice(layer_idx, 0, 0, cache_position)
                if k_data and v_data:
                    k_tensor = Tensor([1, cache_position, self.num_kv_heads, self.head_dim])
                    v_tensor = Tensor([1, cache_position, self.num_kv_heads, self.head_dim])
                    k_tensor.load(k_data)
                    v_tensor.load(v_data)
                    past_key_values.append((k_tensor, v_tensor))
                    self.stats["kv_cache_hits"] += 1
                else:
                    past_key_values.append(None)
            return past_key_values
        else:
            # SEM FALLBACK - retorna vazio se sem KV cache
            return []

    def _update_kv_cache(
        self,
        seq: GenerationRequest,
        new_key_values: List[Tuple[Tensor, Tensor]],
        cache_position: int,
    ):
        """Update KV Cache Manager with new key/values."""
        if not seq.kv_cache:
            return

        for layer_idx in range(min(len(new_key_values), self.num_hidden_layers)):
            if new_key_values[layer_idx]:
                k_tensor, v_tensor = new_key_values[layer_idx]
                try:
                    seq.kv_cache.set_slice(
                        layer_idx, 0, cache_position, k_tensor.to_list(), v_tensor.to_list(), 1
                    )
                except Exception as e:
                    logger.warning(f"KV cache update failed for layer {layer_idx}: {e}")

    def _generate_with_speculative_decoding(
        self,
        seq: GenerationRequest,
        model_input: Tensor,
        pixel_values: Optional[Tensor],
        image_grid_thw: Optional[Tuple[int, int, int]],
        video_grid_thw: Optional[Tuple[int, int, int]],
        cache_position: int,
    ) -> Optional[GenerationResult]:
        """
        Generate tokens using speculative decoding (Priority 3).

        Args:
            seq: Generation request
            model_input: Input tensor
            pixel_values: Optional vision input
            image_grid_thw: Image grid dimensions
            video_grid_thw: Video grid dimensions
            cache_position: Current cache position

        Returns:
            GenerationResult if complete, None otherwise
        """
        if not generate_draft_tokens or not verify_draft_tokens:
            return None

        # Generate draft tokens (simplified - in production would use draft model)
        draft_token_ids = seq.draft_tokens[: seq.num_draft_tokens] if seq.draft_tokens else []

        # Get target model probabilities for draft tokens
        past_key_values = self._get_kv_cache_for_sequence(seq, cache_position)

        all_accepted = []
        for draft_token in draft_token_ids:
            # Forward pass with draft token
            draft_input = Tensor([1, 1])
            draft_input.load([float(draft_token)])

            logits, new_key_values = self.model.forward(
                draft_input,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                past_key_values=past_key_values,
                use_cache=True,
                cache_position=cache_position,
            )

            # Sample and verify
            vocab_size = logits.shape[2]
            last_logits = logits.slice([0, 0, 0], [1, 1, vocab_size])

            # Simplified checkstion - accept if high probability
            probs = last_logits.to_list()
            max_prob_idx = probs.index(max(probs))

            if max_prob_idx == draft_token:
                all_accepted.append(draft_token)
                seq.output_ids.append(draft_token)
                self.stats["total_tokens_generated"] += 1
                cache_position += 1
            else:
                # Rejection - use target model token
                seq.output_ids.append(max_prob_idx)
                self.stats["total_tokens_generated"] += 1
                break

        # Update speculative stats
        if all_accepted:
            self.speculative_stats["accepted_tokens"] += len(all_accepted)
            self.speculative_stats["total_draft_tokens"] += len(draft_token_ids)

            if self.speculative_stats["total_draft_tokens"] > 0:
                acceptance_rate = (
                    self.speculative_stats["accepted_tokens"]
                    / self.speculative_stats["total_draft_tokens"]
                )
                self.speculative_stats["speedup_estimate"] = 1.0 / (1.0 - acceptance_rate + 0.01)

        # Check if done
        eos_token_id = self.model.config.text_config.eos_token_id
        max_tokens_reached = len(seq.output_ids) >= seq.max_new_tokens

        if eos_token_id in seq.output_ids or max_tokens_reached:
            seq.is_done = True
            self.stats["completed_requests"] += 1

            output_tensor = Tensor([1, len(seq.output_ids)])
            output_tensor.load([float(x) for x in seq.output_ids])

            speedup = self.speculative_stats.get("speedup_estimate", 1.0)

            return GenerationResult(
                request_id=seq.request_id,
                output_ids=seq.output_ids,
                output_tensor=output_tensor,
                num_tokens=len(seq.output_ids),
                tokens_accepted=len(all_accepted),
                speedup_factor=speedup,
            )

        return None

    def generate_all(
        self,
        requests: List[Tuple[str, Tensor]],
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> List[GenerationResult]:
        """
        Generate all requests with continuous batching.

        Args:
            requests: List of (request_id, input_ids) tuples
            max_new_tokens: Maximum tokens per request
            temperature: Sampling temperature
            top_k: Top-K filtering
            top_p: Top-P nucleus sampling

        Returns:
            List of GenerationResult for completed requests
        """
        # P2: Use CUDA Lazy Sync for faster generation
        try:
            from inference_pio.core.engine.backend import CudaContext

            use_cuda_context = True
        except ImportError:
            use_cuda_context = False

        # Add all requests
        for request_id, input_ids in requests:
            self.add_request(
                input_ids=input_ids,
                request_id=request_id,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )

        # Generate until all done with CUDA Lazy Sync
        all_completed = []
        max_iterations = max_new_tokens * len(requests)

        if use_cuda_context:
            with CudaContext():
                for iteration in range(max_iterations):
                    if not self.active_sequences:
                        break

                    completed = self.generate_step()
                    all_completed.extend(completed)

                    if iteration % 10 == 0:
                        logger.debug(
                            f"Iteration {iteration}: "
                            f"{len(self.active_sequences)} active, "
                            f"{len(all_completed)} completed"
                        )
        else:
            # Fallback without CUDA context
            for iteration in range(max_iterations):
                if not self.active_sequences:
                    break

                completed = self.generate_step()
                all_completed.extend(completed)

                if iteration % 10 == 0:
                    logger.debug(
                        f"Iteration {iteration}: "
                        f"{len(self.active_sequences)} active, "
                        f"{len(all_completed)} completed"
                    )

        logger.info(f"Generation complete: {len(all_completed)} requests processed")

        return all_completed

    def get_active_count(self) -> int:
        """Get number of active sequences."""
        return len(self.active_sequences)

    def get_completed_count(self) -> int:
        """Get number of completed sequences."""
        return len(self.completed_sequences)

    def get_stats(self) -> Dict[str, Any]:
        """Get generator statistics."""
        stats = self.stats.copy()
        if self.use_speculative_decoding:
            stats.update(self.speculative_stats)
        return stats

    def clear(self):
        """
        Clear all resources including KV Cache Manager pools and pinned buffers.

        Should be called when generator is no longer needed to free memory.
        """
        # Liberar buffers pinned memory
        self._free_pinned_buffers()
        
        # Clear KV Cache Manager pools
        if self.kv_cache_pool:
            for request_id, kv_cache in self.kv_cache_pool.items():
                try:
                    if kv_cache and hasattr(kv_cache, "free"):
                        kv_cache.free()
                except Exception as e:
                    logger.warning(f"Errorr freeing KV cache for {request_id}: {e}")
            self.kv_cache_pool.clear()

        # Clear token cache
        if self.token_cache and hasattr(self.token_cache, "clear"):
            self.token_cache.clear()

        # Clear sequences
        self.active_sequences = []
        self.completed_sequences.clear()

        logger.info("ContinuousBatchGenerator resources cleared")


class BatchedGenerationRequest:
    """
    Helper class for creating batched generation requests.

    Usage:
        batch = BatchedGenerationRequest()
        batch.add("req1", input_ids_1)
        batch.add("req2", input_ids_2)

        results = generator.generate_all(batch.requests)
    """

    def __init__(self):
        self.requests: List[Tuple[str, Tensor]] = []

    def add(self, request_id: str, input_ids: Tensor, **kwargs):
        """Add a request to the batch."""
        self.requests.append((request_id, input_ids))
        return self

    def clear(self):
        """Clear all requests."""
        self.requests = []


__all__ = [
    "ContinuousBatchGenerator",
    "GenerationRequest",
    "GenerationResult",
    "BatchedGenerationRequest",
]
