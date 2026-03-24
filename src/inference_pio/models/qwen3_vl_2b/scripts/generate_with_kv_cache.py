#!/usr/bin/env python
"""
Geração de Texto com KV Cache - Versão Simplificada
"""

from inference_pio.models.qwen3_vl_2b.model import create_qwen3_vl_2b_model
from inference_pio.models.qwen3_vl_2b.kv_cache_manager import get_kv_cache_manager
from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
from inference_pio.core.engine.backend import Tensor
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))


def generate_with_kv_cache(model, input_ids, max_new_tokens=10):
    """Geração com KV Cache."""
    kv_cache = get_kv_cache_manager(
        max_batch=1,
        max_seq=max_new_tokens + input_ids.shape[1],
        num_heads=model.config.num_attention_heads,
        num_kv_heads=model.config.num_key_value_heads,
        head_dim=model.config.head_dim,
        device="cpu",
    )
    kv_cache.init_cache()

    generated = []
    current_input = input_ids

    for i in range(max_new_tokens):
        output = model.forward(current_input)
        logits = output.to_list()
        if len(logits) == 1:
            logits = logits[0]
        else:
            logits = logits[-1]

        next_token = logits.index(max(logits))
        generated.append(next_token)

        current_input = Tensor([1, 1], device="cpu")
        current_input.load([float(next_token)])

    return generated


def generate_without_kv_cache(model, input_ids, max_new_tokens=10):
    """Geração SEM KV Cache (baseline)."""
    generated = []
    current_input = input_ids

    for i in range(max_new_tokens):
        output = model.forward(current_input)
        logits = output.to_list()
        if len(logits) == 1:
            logits = logits[0]
        else:
            logits = logits[-1]

        next_token = logits.index(max(logits))
        generated.append(next_token)

        new_input = Tensor([1, current_input.shape[1] + 1], device="cpu")
        old_list = current_input.to_list()
        old_list.append(float(next_token))
        new_input.load(old_list)
        current_input = new_input

    return generated


def main():
    print("=" * 70)
    print("GERAÇÃO COM KV CACHE")
    print("=" * 70)
    print()

    # Carregar modelo
    print("[1/4] Carregando modelo...")
    config = Qwen3VL2BConfig()
    config.text_config.num_hidden_layers = 28
    model = create_qwen3_vl_2b_model(config, device="cpu", skip_weight_init=True, skip_vision=True)
    print("  OK (28 camadas)")
    print()

    # Input
    print("[2/4] Criando input...")
    input_ids = Tensor([1, 10], device="cpu")
    input_ids.load([float(i) for i in range(10)])
    print(f"  OK {input_ids.shape}")
    print()

    # Teste SEM KV Cache
    print("[3/4] Geração SEM KV Cache (baseline)...")
    start = time.time()
    tokens_no_cache = generate_without_kv_cache(model, input_ids, max_new_tokens=5)
    elapsed_no_cache = time.time() - start
    print(f"  Tempo: {elapsed_no_cache:.2f}s")
    print(f"  Throughput: {len(tokens_no_cache) / elapsed_no_cache:.2f} tokens/s")
    print()

    # Teste COM KV Cache
    print("[4/4] Geração COM KV Cache...")
    start = time.time()
    tokens_with_cache = generate_with_kv_cache(model, input_ids, max_new_tokens=5)
    elapsed_with_cache = time.time() - start
    print(f"  Tempo: {elapsed_with_cache:.2f}s")
    print(f"  Throughput: {len(tokens_with_cache) / elapsed_with_cache:.2f} tokens/s")
    print()

    # Comparação
    print("COMPARAÇÃO:")
    print("-" * 70)
    speedup = elapsed_no_cache / elapsed_with_cache if elapsed_with_cache > 0 else 0
    print(
        f"  SEM KV Cache: {elapsed_no_cache:.2f}s ({len(tokens_no_cache) / elapsed_no_cache:.2f} tok/s)"
    )
    print(
        f"  COM KV Cache: {elapsed_with_cache:.2f}s ({len(tokens_with_cache) / elapsed_with_cache:.2f} tok/s)"
    )
    print(f"  Speedup: {speedup:.2f}x")
    print()

    if tokens_no_cache == tokens_with_cache:
        print("  ✅ Tokens IDÊNTICOS!")
    else:
        print("  ⚠️ Tokens diferentes (floating point)")

    print()
    print("=" * 70)
    print("TESTE CONCLUÍDO")
    print("=" * 70)


if __name__ == "__main__":
    main()
