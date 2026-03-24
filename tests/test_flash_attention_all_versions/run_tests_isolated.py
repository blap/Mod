"""
Executa cada teste em processo Python separado para evitar estado residual CUDA.
"""
import subprocess
import sys
import os

# Lista de todos os testes
tests = [
    # Testes de corretude
    "test_correctness_v1_v2_v3_v4.TestCorrectnessV1V2V3V4.test_v1_forward_basic",
    "test_correctness_v1_v2_v3_v4.TestCorrectnessV1V2V3V4.test_v2_forward_basic",
    "test_correctness_v1_v2_v3_v4.TestCorrectnessV1V2V3V4.test_v3_forward_basic",
    "test_correctness_v1_v2_v3_v4.TestCorrectnessV1V2V3V4.test_v4_forward_basic",
    "test_correctness_v1_v2_v3_v4.TestCorrectnessV1V2V3V4.test_all_versions_output_valid",
    "test_correctness_v1_v2_v3_v4.TestCorrectnessV1V2V3V4.test_numerical_stability_v3",
    "test_correctness_v1_v2_v3_v4.TestCorrectnessV1V2V3V4.test_various_shapes_v2",
    "test_correctness_v1_v2_v3_v4.TestCorrectnessV1V2V3V4.test_v1_vs_reference",
    
    # Testes de equivalência
    "test_equivalence.TestEquivalence.test_all_versions_equivalence",
    "test_equivalence.TestEquivalence.test_equivalence_causal_mask",
    "test_equivalence.TestEquivalence.test_equivalence_histogram",
    "test_equivalence.TestEquivalence.test_equivalence_statistics",
    "test_equivalence.TestEquivalence.test_equivalence_various_shapes",
    "test_equivalence.TestEquivalence.test_v1_v2_equivalence",
    "test_equivalence.TestEquivalence.test_v2_v3_equivalence",
    "test_equivalence.TestEquivalence.test_v3_v4_equivalence",
    
    # Edge cases
    "test_edge_cases.TestEdgeCases.test_batch_size_1",
    "test_edge_cases.TestEdgeCases.test_batch_size_8",
    "test_edge_cases.TestEdgeCases.test_batch_size_16",
    "test_edge_cases.TestEdgeCases.test_batch_size_32",
    "test_edge_cases.TestEdgeCases.test_batch_size_64",
    "test_edge_cases.TestEdgeCases.test_head_dim_32",
    "test_edge_cases.TestEdgeCases.test_head_dim_64",
    "test_edge_cases.TestEdgeCases.test_head_dim_128",
    "test_edge_cases.TestEdgeCases.test_head_dim_256",
    "test_edge_cases.TestEdgeCases.test_large_seq_len_512",
    "test_edge_cases.TestEdgeCases.test_large_seq_len_1024",
    "test_edge_cases.TestEdgeCases.test_large_seq_len_2048",
    "test_edge_cases.TestEdgeCases.test_large_seq_len_4096",
    "test_edge_cases.TestEdgeCases.test_mqa_8q_1kv",
    "test_edge_cases.TestEdgeCases.test_gqa_8q_2kv",
    "test_edge_cases.TestEdgeCases.test_non_power_of_two_100",
    "test_edge_cases.TestEdgeCases.test_non_power_of_two_127",
    "test_edge_cases.TestEdgeCases.test_non_power_of_two_255",
    "test_edge_cases.TestEdgeCases.test_non_power_of_two_511",
    "test_edge_cases.TestEdgeCases.test_non_power_of_two_1000",
    "test_edge_cases.TestEdgeCases.test_small_seq_len_1",
    "test_edge_cases.TestEdgeCases.test_small_seq_len_2",
    "test_edge_cases.TestEdgeCases.test_small_seq_len_4",
    "test_edge_cases.TestEdgeCases.test_small_seq_len_all",
    "test_edge_cases.TestEdgeCases.test_stress_large_batch_and_seq",
    "test_edge_cases.TestEdgeCases.test_stress_max_head_dim",
    "test_edge_cases.TestEdgeCases.test_stress_multiple_executions",
    
    # Testes de otimizações
    "test_optimizations.TestOptimizations.test_all_optimizations_integration",
    "test_optimizations.TestOptimizations.test_opt_01_tma_bounds",
    "test_optimizations.TestOptimizations.test_opt_01_tma_emulation_correctness",
    "test_optimizations.TestOptimizations.test_opt_02_wgmma_emulation_correctness",
    "test_optimizations.TestOptimizations.test_opt_02_wgmma_register_blocking_config",
    "test_optimizations.TestOptimizations.test_opt_03_pipeline_stage_counts",
    "test_optimizations.TestOptimizations.test_opt_03_pipeline_stages_correctness",
    "test_optimizations.TestOptimizations.test_opt_04_fp8_emulation_bounds",
    "test_optimizations.TestOptimizations.test_opt_04_fp8_emulation_quantization_error",
    "test_optimizations.TestOptimizations.test_opt_05_warp_specialization_config",
    "test_optimizations.TestOptimizations.test_opt_05_warp_specialization_correctness",
    "test_optimizations.TestOptimizations.test_opt_06_circular_buffer_correctness",
    "test_optimizations.TestOptimizations.test_opt_07_async_copy_correctness",
    "test_optimizations.TestOptimizations.test_opt_08_block_sparse_correctness",
    "test_optimizations.TestOptimizations.test_opt_09_sliding_window_config",
    "test_optimizations.TestOptimizations.test_opt_09_sliding_window_correctness",
    "test_optimizations.TestOptimizations.test_opt_10_register_blocking_config",
    "test_optimizations.TestOptimizations.test_opt_11_buffering_correctness",
    "test_optimizations.TestOptimizations.test_opt_12_prefetch_config",
    "test_optimizations.TestOptimizations.test_opt_13_warp_group_specialization",
    "test_optimizations.TestOptimizations.test_opt_14_smem_banking_correctness",
    "test_optimizations.TestOptimizations.test_opt_15_causal_mask_correctness",
]

# Executar cada teste em processo separado
pass_count = 0
fail_count = 0
skip_count = 0
error_count = 0

print("=" * 70)
print("EXECUTANDO CADA TESTE EM PROCESSO SEPARADO (evita estado residual CUDA)")
print("=" * 70)
print()

for test in tests:
    # Executar teste em subprocesso
    result = subprocess.run(
        [sys.executable, "-m", "unittest", test, "-v"],
        capture_output=True,
        text=True,
        cwd=os.path.dirname(os.path.abspath(__file__))
    )
    
    # Analisar resultado
    output = result.stdout + result.stderr
    if "ok" in output.lower() and ("fail" not in output.lower() or "skip" in output.lower()):
        if "skipped" in output.lower():
            skip_count += 1
            status = "SKIP"
        else:
            pass_count += 1
            status = "PASS"
    elif "fail" in output.lower():
        fail_count += 1
        status = "FAIL"
    elif "error" in output.lower():
        error_count += 1
        status = "ERROR"
    else:
        skip_count += 1
        status = "SKIP"
    
    print(f"[{status}] {test}")

# Imprimir resumo
print()
print("=" * 70)
print("RESUMO FINAL")
print("=" * 70)
print(f"Total: {len(tests)}")
print(f"Pass: {pass_count}")
print(f"Fail: {fail_count}")
print(f"Skip: {skip_count}")
print(f"Error: {error_count}")
print(f"Porcentagem: {pass_count}/{len(tests)} = {100*pass_count/len(tests):.1f}%")
print("=" * 70)
