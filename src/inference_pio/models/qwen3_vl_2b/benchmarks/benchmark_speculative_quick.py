#!/usr/bin/env python3
"""
Benchmark rápido para validar speculative decoding.

Este script mede o speedup do speculative decoding comparado com geração padrão.

Usage:
    python models/qwen3_vl_2b/benchmarks/benchmark_speculative_quick.py
"""

import logging
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

# Adicionar root do projeto ao path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

def mock_inferencer_setup():
    """Configurar mocks para Inferencer."""
    from inference_pio.plugins.speculative_decode.speculative_decoder_wrapper import (
        SpeculativeDecoder,
    )

    # Criar decoder real
    decoder = SpeculativeDecoder(k=5, vocab_size=151936)

    # Mock mínimo do Inferencer
    from inference_pio.models.qwen3_vl_2b.inferencer import Inferencer

    inferencer_with_spec = object.__new__(Inferencer)
    inferencer_with_spec.speculative_decoder = decoder
    inferencer_with_spec.enable_speculative = True
    inferencer_with_spec.max_new_tokens = 50
    inferencer_with_spec.tokenizer = MagicMock()
    inferencer_with_spec.tokenizer.special_tokens = {"eos": 151643}
    inferencer_with_spec.model = {
        "embed_tokens": [0.0] * (151936 * 2048),
        "layers": [],
        "norm_weight": [1.0] * 2048,
    }
    inferencer_with_spec.cpp_ops = MagicMock()
    inferencer_with_spec.cpp_ops.available = False

    inferencer_without_spec = object.__new__(Inferencer)
    inferencer_without_spec.speculative_decoder = None
    inferencer_without_spec.enable_speculative = False
    inferencer_without_spec.max_new_tokens = 50
    inferencer_without_spec.tokenizer = MagicMock()
    inferencer_without_spec.tokenizer.special_tokens = {"eos": 151643}
    inferencer_without_spec.model = {
        "embed_tokens": [0.0] * (151936 * 2048),
        "layers": [],
        "norm_weight": [1.0] * 2048,
    }
    inferencer_without_spec.cpp_ops = MagicMock()
    inferencer_without_spec.cpp_ops.available = False

    return inferencer_with_spec, inferencer_without_spec


def benchmark_generation(inferencer, input_ids, max_tokens, method_name):
    """Benchmark de geração."""
    method = getattr(inferencer, method_name)

    start = time.perf_counter()
    tokens = method(
        input_ids,
        max_new_tokens=max_tokens,
        temperature=0.7,
        top_p=0.9,
        top_k=40,
    )
    elapsed = time.perf_counter() - start

    tokens_per_sec = len(tokens) / elapsed if elapsed > 0 else 0

    return {
        "tokens": len(tokens),
        "time": elapsed,
        "tokens_per_sec": tokens_per_sec,
    }


def main():
    """Executar benchmark."""
    print("=" * 70)
    print("BENCHMARK SPECULATIVE DECODING (RÁPIDO)")
    print("=" * 70)
    print()

    # Setup
    print("Configurar Inferencer...")
    inferencer_with_spec, inferencer_without_spec = mock_inferencer_setup()
    print("✓ Setup completo")
    print()

    # Input
    input_ids = [101, 102, 103]
    max_tokens = 20

    print(f"Input: {len(input_ids)} tokens")
    print(f"Max tokens: {max_tokens}")
    print()

    # Benchmark com speculative
    print("Benchmark com Speculative Decoding...")
    result_with_spec = benchmark_generation(
        inferencer_with_spec,
        input_ids,
        max_tokens,
        '_generate_speculative'
    )
    print(f"  Tokens: {result_with_spec['tokens']}")
    print(f"  Tempo: {result_with_spec['time']:.4f}s")
    print(f"  Tokens/s: {result_with_spec['tokens_per_sec']:.2f}")
    print()

    # Benchmark sem speculative
    print("Benchmark sem Speculative Decoding...")
    result_without_spec = benchmark_generation(
        inferencer_without_spec,
        input_ids,
        max_tokens,
        '_generate_tokens'
    )
    print(f"  Tokens: {result_without_spec['tokens']}")
    print(f"  Tempo: {result_without_spec['time']:.4f}s")
    print(f"  Tokens/s: {result_without_spec['tokens_per_sec']:.2f}")
    print()

    # Calcular speedup
    if result_without_spec['time'] > 0 and result_with_spec['time'] > 0:
        speedup = result_without_spec['time'] / result_with_spec['time']
        print(f"Speedup: {speedup:.2f}x")

        if speedup > 1.0:
            print(f"✓ Speculative decoding é {speedup:.2f}x mais rápido")
        elif speedup < 1.0:
            print(f"⚠ Speculative decoding está {1/speedup:.2f}x mais lento (overhead esperado para k pequeno)")
        else:
            print("= Performance equivalente")
    else:
        print("⚠ Não foi possível calcular speedup (tempo zero)")

    print()
    print("=" * 70)
    print("BENCHMARK COMPLETO")
    print("=" * 70)


if __name__ == "__main__":
    main()
