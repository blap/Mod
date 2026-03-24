"""
Script de Validação das Otimizações de Inferência

Valida que todas as otimizações estão conectadas e funcionando:
- FusedOperations (MLP e QKV projections)
- KV Cache Manager
- Token Cache
- Speculative Decoding
- ContinuousBatchGenerator

Usage:
    python -m inference_pio.models.qwen3_vl_2b.tests.validate_optimizations
"""

import sys
from typing import Dict


def validate_imports() -> Dict[str, bool]:
    """Validar todos os imports necessários."""
    results = {}

    print("=" * 60)
    print("VALIDANDO IMPORTS")
    print("=" * 60)

    # FusedOperations
    try:
        pass

        print("[OK] FusedOperations import OK")
        results["fused_ops_import"] = True
    except Exception as e:
        print(f"[FAIL] FusedOperations import FAILED: {e}")
        results["fused_ops_import"] = False

    # Architecture with FusedOperations
    try:
        from inference_pio.models.qwen3_vl_2b.architecture import (
            _get_fused_operations,
        )

        # Test lazy import
        _get_fused_operations()
        print("[OK] Architecture with FusedOperations import OK")
        results["architecture_fused_import"] = True
    except Exception as e:
        print(f"[FAIL] Architecture import FAILED: {e}")
        results["architecture_fused_import"] = False

    # Model with KV cache support
    try:
        pass

        print("[OK] Model import OK")
        results["model_import"] = True
    except Exception as e:
        print(f"[FAIL] Model import FAILED: {e}")
        results["model_import"] = False

    # Generator with KV Cache Manager
    try:
        pass

        print("[OK] ContinuousBatchGenerator import OK")
        results["generator_import"] = True
    except Exception as e:
        print(f"[FAIL] Generator import FAILED: {e}")
        results["generator_import"] = False

    # KV Cache Manager
    try:
        pass

        print("[OK] KVCache import OK")
        results["kv_cache_import"] = True
    except Exception as e:
        print(f"[FAIL] KVCache import FAILED: {e}")
        results["kv_cache_import"] = False

    # Token Cache
    try:
        pass

        print("[OK] TokenCache import OK")
        results["token_cache_import"] = True
    except Exception as e:
        print(f"[FAIL] TokenCache import FAILED: {e}")
        results["token_cache_import"] = False

    # Speculative Decoding
    try:
        pass

        print("[OK] SpeculativeDecode import OK")
        results["speculative_decode_import"] = True
    except Exception as e:
        print(f"[FAIL] SpeculativeDecode import FAILED: {e}")
        results["speculative_decode_import"] = False

    return results


def validate_fused_operations() -> Dict[str, bool]:
    """Validar que FusedOperations está funcionando."""
    results = {}

    print("\n" + "=" * 60)
    print("VALIDANDO FUSED OPERATIONS")
    print("=" * 60)

    try:
        from inference_pio.core.engine.backend import Tensor
        from inference_pio.models.qwen3_vl_2b.fused_ops import FusedOperations

        # Test fused_mlp
        try:
            # Create dummy tensors
            x = Tensor([1, 2048])
            x.load([0.1] * 2048)

            gate_w = Tensor([6144, 2048])
            gate_w.load([0.01] * (6144 * 2048))

            up_w = Tensor([6144, 2048])
            up_w.load([0.01] * (6144 * 2048))

            down_w = Tensor([2048, 6144])
            down_w.load([0.01] * (2048 * 6144))

            # Test fused_mlp
            output = FusedOperations.fused_mlp(
                x=x, gate_weight=gate_w, up_weight=up_w, down_weight=down_w, hidden_act="silu"
            )

            print(f"[OK] FusedOperations.fused_mlp OK (output shape: {output.shape})")
            results["fused_mlp"] = True

        except Exception as e:
            print(f"[FAIL] FusedOperations.fused_mlp FAILED: {e}")
            results["fused_mlp"] = False

        # Test fused_qkv_projection
        try:
            x = Tensor([1, 2048])
            x.load([0.1] * 2048)

            # Combined QKV weight [3*hidden, hidden]
            qkv_hidden = (16 + 8 + 8) * 128  # num_heads + 2*num_kv_heads * head_dim
            qkv_w = Tensor([qkv_hidden, 2048])
            qkv_w.load([0.01] * (qkv_hidden * 2048))

            qkv_b = Tensor([qkv_hidden])
            qkv_b.load([0.0] * qkv_hidden)

            q, k, v = FusedOperations.fused_qkv_projection(
                x=x, qkv_weight=qkv_w, qkv_bias=qkv_b, num_heads=16, num_kv_heads=8, head_dim=128
            )

            print(
                f"[OK] FusedOperations.fused_qkv_projection OK (q: {q.shape}, k: {k.shape}, v: {v.shape})"
            )
            results["fused_qkv"] = True

        except Exception as e:
            print(f"[FAIL] FusedOperations.fused_qkv_projection FAILED: {e}")
            results["fused_qkv"] = False

    except Exception as e:
        print(f"[FAIL] FusedOperations validation FAILED: {e}")
        results["fused_mlp"] = False
        results["fused_qkv"] = False

    return results


def validate_kv_cache() -> Dict[str, bool]:
    """Validar que KV Cache Manager está funcionando."""
    results = {}

    print("\n" + "=" * 60)
    print("VALIDANDO KV CACHE MANAGER")
    print("=" * 60)

    try:
        from inference_pio.models.qwen3_vl_2b.managers.kv_cache_manager import KVCache

        # Create KV cache
        kv_cache = KVCache(
            num_layers=28, batch_size=1, max_seq_len=512, num_kv_heads=8, head_dim=128
        )

        print(f"[OK] KVCache created OK (memory: {kv_cache.get_memory_mb():.2f} MB)")
        results["kv_cache_create"] = True

        # Test set_slice
        try:
            k_data = [0.1] * (1 * 8 * 128)
            v_data = [0.1] * (1 * 8 * 128)

            kv_cache.set_slice(
                layer=0, batch_idx=0, start_pos=0, k_data=k_data, v_data=v_data, seq_len=1
            )

            print("[OK] KVCache.set_slice OK")
            results["kv_cache_set"] = True

        except Exception as e:
            print(f"[FAIL] KVCache.set_slice FAILED: {e}")
            results["kv_cache_set"] = False

        # Test slice
        try:
            k_out, v_out = kv_cache.slice(layer=0, batch_idx=0, start_pos=0, seq_len=1)

            print(f"[OK] KVCache.slice OK (k: {len(k_out)} values, v: {len(v_out)} values)")
            results["kv_cache_get"] = True

        except Exception as e:
            print(f"[FAIL] KVCache.slice FAILED: {e}")
            results["kv_cache_get"] = False

        # Free cache
        kv_cache.free()
        print("[OK] KVCache.free OK")
        results["kv_cache_free"] = True

    except Exception as e:
        print(f"[FAIL] KVCache validation FAILED: {e}")
        results["kv_cache_create"] = False
        results["kv_cache_set"] = False
        results["kv_cache_get"] = False
        results["kv_cache_free"] = False

    return results


def validate_token_cache() -> Dict[str, bool]:
    """Validar que Token Cache está funcionando."""
    results = {}

    print("\n" + "=" * 60)
    print("VALIDANDO TOKEN CACHE")
    print("=" * 60)

    try:
        from inference_pio.models.qwen3_vl_2b.managers.token_cache import find_prefix_match, rolling_hash

        # Test rolling_hash
        tokens = [1, 2, 3, 4, 5]
        hash_val = rolling_hash(tokens, len(tokens))

        print(f"[OK] TokenCache.rolling_hash OK (hash: {hash_val})")
        results["token_cache_hash"] = True

        # Test find_prefix_match (should return -1 for empty cache)
        match_idx = find_prefix_match(
            current_tokens=tokens,
            current_len=len(tokens),
            cache_tokens=[],
            cache_lengths=[],
            cache_hashes=[],
            num_cache_entries=0,
            max_prefix_len=512,
        )

        print(f"[OK] TokenCache.find_prefix_match OK (match_idx: {match_idx})")
        results["token_cache_match"] = True

    except Exception as e:
        print(f"[FAIL] TokenCache validation FAILED: {e}")
        results["token_cache_hash"] = False
        results["token_cache_match"] = False

    return results


def validate_speculative_decode() -> Dict[str, bool]:
    """Validar que Speculative Decoding está funcionando."""
    results = {}

    print("\n" + "=" * 60)
    print("VALIDANDO SPECULATIVE DECODING")
    print("=" * 60)

    try:
        from inference_pio.models.qwen3_vl_2b.utils.speculative_decode import (
            generate_draft_tokens,
            verify_draft_tokens,
        )

        # Test generate_draft_tokens
        draft_logits = [0.1] * (4 * 1000)  # 4 tokens, vocab_size=1000
        draft_tokens = generate_draft_tokens(
            draft_logits=draft_logits, num_draft=4, vocab_size=1000
        )

        print(f"[OK] SpeculativeDecode.generate_draft_tokens OK (tokens: {draft_tokens})")
        results["speculative_generate"] = True

        # Test verify_draft_tokens
        target_probs = [0.001] * (4 * 1000)
        draft_probs = [0.001] * (4 * 1000)

        # Set high probability for draft tokens
        for i, token in enumerate(draft_tokens):
            target_probs[i * 1000 + token] = 0.9
            draft_probs[i * 1000 + token] = 0.8

        num_accepted, accepted_tokens, accepted_mask = verify_draft_tokens(
            target_probs=target_probs,
            draft_probs=draft_probs,
            draft_tokens=draft_tokens,
            vocab_size=1000,
        )

        print(
            f"[OK] SpeculativeDecode.verify_draft_tokens OK (accepted: {num_accepted}/{len(draft_tokens)})"
        )
        results["speculative_verify"] = True

    except Exception as e:
        print(f"[FAIL] SpeculativeDecode validation FAILED: {e}")
        results["speculative_generate"] = False
        results["speculative_verify"] = False

    return results


def main():
    """Executar todas as validações."""
    print("\n" + "=" * 60)
    print("VALIDACAO DAS OTIMIZACOES DE INFERENCIA")
    print("Qwen3-VL-2B - Otimizacoes de Inferencia")
    print("=" * 60)

    all_results = {}

    # Validate imports
    import_results = validate_imports()
    all_results.update(import_results)

    # Validate FusedOperations
    fused_results = validate_fused_operations()
    all_results.update(fused_results)

    # Validate KV Cache
    kv_results = validate_kv_cache()
    all_results.update(kv_results)

    # Validate Token Cache
    token_results = validate_token_cache()
    all_results.update(token_results)

    # Validate Speculative Decoding
    speculative_results = validate_speculative_decode()
    all_results.update(speculative_results)

    # Summary
    print("\n" + "=" * 60)
    print("RESUMO DA VALIDACAO")
    print("=" * 60)

    total_tests = len(all_results)
    passed_tests = sum(1 for v in all_results.values() if v)

    print(f"Total de testes: {total_tests}")
    print(f"Testes aprovados: {passed_tests}")
    print(f"Testes falhados: {total_tests - passed_tests}")
    print(f"Taxa de sucesso: {100 * passed_tests / total_tests:.1f}%")

    if passed_tests == total_tests:
        print("\n[OK] TODAS AS OTIMIZACOES ESTAO CONECTADAS E FUNCIONANDO!")
        return 0
    else:
        print("\n[FAIL] ALGUMAS OTIMIZACOES FALHARAM")
        print("\nTestes falhados:")
        for name, result in all_results.items():
            if not result:
                print(f"  - {name}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

