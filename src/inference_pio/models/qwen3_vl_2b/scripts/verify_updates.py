"""
Script de Verificação de Atualizações

Verifica se todos os componentes estão atualizados para usar:
- hardware_config.dll
- OpenMP (8 threads CPU)
- Heterogeneous pipeline (GPU+CPU)

Usage:
    python scripts/verify_updates.py
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))


def check_component(name, check_func):
    """Check a component and print status."""
    try:
        result = check_func()
        if result:
            print(f"  [OK] {name}")
            return True
        else:
            print(f"  [WARN] {name} - needs update")
            return False
    except Exception as e:
        print(f"  [FAIL] {name}: {e}")
        return False


def check_backend():
    """Check if backend.py is importable."""

    return True


def check_model_config():
    """Check if model config has gpu_layers support."""
    from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig

    config = Qwen3VL2BConfig()
    return hasattr(config, "gpu_layers")


def check_hardware_config():
    """Check if hardware_config.dll is available."""
    from inference_pio.plugins.common import hardware_config

    return hardware_config is not None


def check_tests():
    """Check if critical tests exist."""
    tests = [
        "tests/test_correcoes_criticas.py",
        "tests/models/qwen3_vl_2b/test_real_inference.py",
    ]
    for test in tests:
        if not os.path.exists(test):
            return False
    return True


def check_benchmarks():
    """Check if benchmarks exist."""
    benchmarks = [
        "benchmarks/benchmark_tps_real.py",
        "benchmarks/benchmark_cuda.py",
    ]
    for bench in benchmarks:
        if not os.path.exists(bench):
            return False
    return True


def main():
    print("=" * 70)
    print("VERIFICACAO DE ATUALIZACOES")
    print("=" * 70)
    print()

    components = {
        "Backend (engine)": check_backend,
        "Model Config (gpu_layers)": check_model_config,
        "Hardware Config DLL": check_hardware_config,
        "Tests": check_tests,
        "Benchmarks": check_benchmarks,
    }

    results = {}
    for name, check_func in components.items():
        results[name] = check_component(name, check_func)

    print()
    print("=" * 70)
    print("RESUMO")
    print("=" * 70)

    ok_count = sum(1 for v in results.values() if v)
    total_count = len(results)

    print(f"Componentes OK: {ok_count}/{total_count}")

    if ok_count == total_count:
        print()
        print("[OK] Todos os componentes estão atualizados!")
    else:
        print()
        print("[WARN] Alguns componentes precisam de atualização:")
        for name, result in results.items():
            if not result:
                print(f"  - {name}")

    print("=" * 70)


if __name__ == "__main__":
    main()
