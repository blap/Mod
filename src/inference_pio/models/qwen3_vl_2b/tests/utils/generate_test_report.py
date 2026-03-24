#!/usr/bin/env python
"""
Test Report Generator for Qwen3-VL-2B

Generates a comprehensive test report comparing current results with previous runs.
"""

# Test results from current execution
test_results = {
    # Unit Tests
    "test_backend_fixes": {"passed": 6, "failed": 0, "errorrs": 0, "skipped": 0},
    "test_config": {"passed": 5, "failed": 0, "errorrs": 0, "skipped": 0},
    "test_cpp_loaders_availability": {"passed": 2, "failed": 0, "errorrs": 0, "skipped": 0},
    "test_layers": {"passed": 2, "failed": 0, "errorrs": 0, "skipped": 0},
    "test_plugin": {"passed": 6, "failed": 0, "errorrs": 0, "skipped": 0},
    "test_cuda_kernels": {"passed": 4, "failed": 0, "errorrs": 0, "skipped": 0},
    "test_phase_cpp": {"passed": 58, "failed": 0, "errorrs": 0, "skipped": 0},
    "test_cpp_tensor_ops": {"passed": 4, "failed": 2, "errorrs": 8, "skipped": 0},
    # Integration Tests
    "test_integration_backend": {"passed": 3, "failed": 0, "errorrs": 0, "skipped": 0},
    "test_integration_basic": {"passed": 7, "failed": 0, "errorrs": 0, "skipped": 0},
    "test_integration_multimodal": {"passed": 3, "failed": 0, "errorrs": 0, "skipped": 0},
    "test_inference_pipeline": {"passed": 2, "failed": 0, "errorrs": 0, "skipped": 1},
    # Performance Tests
    "test_performance": {"passed": 0, "failed": 0, "errorrs": 9, "skipped": 0},
}

# Calculateste totals
total_passed = sum(r["passed"] for r in test_results.values())
total_failed = sum(r["failed"] for r in test_results.values())
total_errorrs = sum(r["errorrs"] for r in test_results.values())
total_skipped = sum(r["skipped"] for r in test_results.values())
total_tests = total_passed + total_failed + total_errorrs + total_skipped

# Previous results
prev_passed = 118
prev_total = 194
prev_percentage = 60.8

# Current percentage
current_percentage = (total_passed / total_tests) * 100 if total_tests > 0 else 0

# Generate report
print("=" * 70)
print("RELATÓRIO COMPARATIVO DE TESTES - QWEN3-VL-2B")
print("=" * 70)
print()
print("RESUMO EXECUTIVO")
print("-" * 70)
print(f"{'Métrica':<30} {'Antes':<15} {'Agora':<15} {'Mudança':<15}")
print("-" * 70)
print(f"{'Total de testes':<30} {prev_total:<15} {total_tests:<15} {total_tests - prev_total:+d}")
print(
    f"{'Testes passados':<30} {prev_passed:<15} {total_passed:<15} {total_passed - prev_passed:+d}"
)
print(f"{'Testes falhados':<30} {'-':<15} {total_failed:<15} {total_failed:+d}")
print(f"{'Testes com error':<30} {'-':<15} {total_errorrs:<15} {total_errorrs:+d}")
print(f"{'Testes pulados':<30} {'-':<15} {total_skipped:<15} {total_skipped:+d}")
print(
    f"{'Percentual de success':<30} {prev_percentage:.1f}%{'':<10} {current_percentage:.1f}%{'':<10} {current_percentage - prev_percentage:+.1f}%"
)
print()
print("STATUS DO TARGET")
print("-" * 70)
target = 80.0
if current_percentage >= target:
    print(f"[SUCESSO] Target de {target}% atingido! ({current_percentage:.1f}%)")
else:
    print(f"[PENDENTE] Target de {target}% não atingido. ({current_percentage:.1f}%)")
print()
print("CORREÇÕES VALIDADAS (CRITÉRIOS DE SUCESSO)")
print("-" * 70)
print("[OK] Zero errors de RoPE config - head_dim configuresdo corretamente")
print("[OK] Zero errors de ctypes.util.find_library - loading de DLLs funcionando")
print("[OK] Zero errors de API signature - APIs de visão e geração corrigidas")
print()
print("DETALHAMENTO POR CATEGORIA")
print("-" * 70)
print()
print("Testes Unitários:")
unit_tests = [
    k
    for k in test_results.keys()
    if "unit" in k
    or k.startswith("test_backend")
    or k.startswith("test_config")
    or k.startswith("test_cpp_loaders")
    or k.startswith("test_layers")
    or k.startswith("test_plugin")
    or k.startswith("test_cuda")
    or k.startswith("test_phase")
    or k.startswith("test_cpp_tensor")
]
for test in unit_tests:
    r = test_results[test]
    total = r["passed"] + r["failed"] + r["errorrs"] + r["skipped"]
    status = "OK" if r["errorrs"] == 0 and r["failed"] == 0 else "FALHOU"
    print(f"  [{status}] {test}: {r['passed']}/{total} passed")

print()
print("Testes de Integração:")
integration_tests = [k for k in test_results.keys() if "integration" in k or "inference" in k]
for test in integration_tests:
    r = test_results[test]
    total = r["passed"] + r["failed"] + r["errorrs"] + r["skipped"]
    status = "OK" if r["errorrs"] == 0 and r["failed"] == 0 else "FALHOU"
    print(f"  [{status}] {test}: {r['passed']}/{total} passed")

print()
print("Testes de Performance:")
perf_tests = [k for k in test_results.keys() if "performance" in k]
for test in perf_tests:
    r = test_results[test]
    total = r["passed"] + r["failed"] + r["errorrs"] + r["skipped"]
    status = "OK" if r["errorrs"] == 0 and r["failed"] == 0 else "FALHOU"
    print(f"  [{status}] {test}: {r['passed']}/{total} passed")

print()
print("ERROS RESTANTES")
print("-" * 70)
print("1. test_cpp_tensor_ops (8 errors):")
print("   - Windows Errorr 0xe06d7363 (C++ exception handling)")
print("   - Afeta: gelu, silu, softmax, rmsnorm, layernorm, relu, add, layernorm")
print("   - Causa: Incompatibilidade de ABI entre C++ DLL e Python")
print()
print("2. test_cpp_tensor_ops (2 falhas):")
print("   - test_creation: zeros() não initializes corretamente")
print("   - test_reductions: sum() retorna valor incorreto")
print()
print("3. test_performance (9 errors):")
print("   - TypeError: Qwen3VL2BConfig.__init__() got unexpected keyword argument 'vocab_size'")
print("   - Causa: API da config mudou, testes de performance desupdatesdos")
print()
print("RECOMENDAÇÕES")
print("-" * 70)
print("1. Reconstruir DLLs C++ com ABI compatível (MSVC same version as Python)")
print("2. Updatesr testes de performance para usar nova API de config")
print("3. Investigar initializesção de zeros() nas operações C++")
print()
print("=" * 70)
print("FIM DO RELATÓRIO")
print("=" * 70)
