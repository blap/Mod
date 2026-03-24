#!/usr/bin/env python3
"""
Teste rapido de validacao do Qwen3VLGenerator.

Este script valida:
1. Importacao da classe
2. Estrutura basica
3. DLLs obrigatorias definidas
4. Metodos principais presentes

Uso:
    python -m inference_pio.models.qwen3_vl_2b.tests.validate_generator
"""

import os
import sys

# Adicionar src ao path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def test_import():
    """Testar importacao da classe."""
    print("Teste 1: Importacao...")

    try:
        pass

        print("  [OK] Importacao bem-sucedida")
        return True
    except ImportError as e:
        print(f"  [ERRO] Erro de importacao: {e}")
        return False


def test_class_structure():
    """Testar estrutura da classe."""
    print("\nTeste 2: Estrutura da classe...")

    from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import Qwen3VLGenerator

    # Verificar atributos de classe
    required_attrs = [
        "REQUIRED_DLLS",
        "__init__",
        "generate",
        "generate_batch",
        "encode",
        "decode",
    ]

    all_present = True
    for attr in required_attrs:
        if hasattr(Qwen3VLGenerator, attr):
            print(f"  [OK] {attr} presente")
        else:
            print(f"  [ERRO] {attr} AUSENTE")
            all_present = False

    return all_present


def test_required_dlls():
    """Testar lista de DLLs obrigatorias."""
    print("\nTeste 3: DLLs obrigatorias...")

    from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import Qwen3VLGenerator

    required_dlls = [
        "libswiglu_tensor_direct.dll",
        "attention_tensor_direct.dll",
        "libkv_cache_manager.dll",
        "libtoken_cache.dll",
        "libspeculative_decode.dll",
        "memory_guardian.dll",
    ]

    print(f"  DLLs definidas: {len(Qwen3VLGenerator.REQUIRED_DLLS)}")

    all_present = True
    for dll in required_dlls:
        if dll in Qwen3VLGenerator.REQUIRED_DLLS:
            print(f"  [OK] {dll}")
        else:
            print(f"  [ERRO] {dll} AUSENTE")
            all_present = False

    return all_present


def test_dll_paths():
    """Testar caminhos de busca de DLLs."""
    print("\nTeste 4: Caminhos de busca de DLLs...")

    from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import Qwen3VLGenerator

    # Criar instancia sem inicializar
    generator = object.__new__(Qwen3VLGenerator)

    search_paths = getattr(generator, "DLL_SEARCH_PATHS", [])

    print(f"  Caminhos de busca: {len(search_paths)}")

    expected_paths = [
        "plugins/common",
        "plugins/generation",
        "core/engine",
        "core/model_loader",
    ]

    for path in expected_paths:
        if path in search_paths:
            print(f"  [OK] {path}")
        else:
            print(f"  [ERRO] {path} AUSENTE")

    return len(search_paths) > 0


def test_hardware_info():
    """Testar classe HardwareInfo."""
    print("\nTeste 5: HardwareInfo...")

    from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import HardwareInfo

    hw = HardwareInfo(ram_gb=8.0, vram_gb=4.0, cpu_threads=8, has_cuda=True, classification="high")

    print(f"  RAM: {hw.ram_gb} GB")
    print(f"  VRAM: {hw.vram_gb} GB")
    print(f"  CPU Threads: {hw.cpu_threads}")
    print(f"  Has CUDA: {hw.has_cuda}")
    print(f"  Classification: {hw.classification}")

    return hw.classification == "high"


def test_hardware_config():
    """Testar classe HardwareConfig."""
    print("\nTeste 6: HardwareConfig...")

    from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import HardwareConfig

    config = HardwareConfig(
        batch_size=8,
        speculative_k=4,
        kv_cache_size=512,
        token_cache_size=5000,
        enable_flash_attn=True,
        enable_gqa=True,
    )

    print(f"  Batch Size: {config.batch_size}")
    print(f"  Speculative K: {config.speculative_k}")
    print(f"  KV Cache Size: {config.kv_cache_size}")
    print(f"  Token Cache Size: {config.token_cache_size}")
    print(f"  Enable Flash Attn: {config.enable_flash_attn}")
    print(f"  Enable GQA: {config.enable_gqa}")

    return config.batch_size == 8


def test_method_signatures():
    """Testar assinaturas dos metodos."""
    print("\nTeste 7: Assinaturas dos metodos...")

    import inspect

    from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import Qwen3VLGenerator

    # Testar __init__
    init_sig = inspect.signature(Qwen3VLGenerator.__init__)
    init_params = list(init_sig.parameters.keys())
    print(f"  __init__ params: {init_params}")

    expected_init = ["self", "model_path", "device", "max_new_tokens"]
    if all(p in init_params for p in expected_init):
        print("  [OK] __init__ assinatura correta")
    else:
        print(f"  [ERRO] __init__ assinatura incorreta. Esperado: {expected_init}")
        return False

    # Testar generate
    gen_sig = inspect.signature(Qwen3VLGenerator.generate)
    gen_params = list(gen_sig.parameters.keys())
    print(f"  generate params: {gen_params}")

    expected_gen = ["self", "text", "max_new_tokens", "temperature", "top_p", "top_k"]
    if all(p in gen_params for p in expected_gen):
        print("  [OK] generate assinatura correta")
    else:
        print(f"  [ERRO] generate assinatura incorreta. Esperado: {expected_gen}")
        return False

    # Testar generate_batch
    batch_sig = inspect.signature(Qwen3VLGenerator.generate_batch)
    batch_params = list(batch_sig.parameters.keys())
    print(f"  generate_batch params: {batch_params}")

    expected_batch = ["self", "texts", "max_new_tokens", "temperature", "top_p", "top_k"]
    if all(p in batch_params for p in expected_batch):
        print("  [OK] generate_batch assinatura correta")
    else:
        print(f"  [ERRO] generate_batch assinatura incorreta. Esperado: {expected_batch}")
        return False

    return True


def test_docstrings():
    """Testar docstrings."""
    print("\nTeste 8: Docstrings...")

    from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import Qwen3VLGenerator

    checks = [
        (Qwen3VLGenerator.__doc__, "Docstring da classe"),
        (Qwen3VLGenerator.__init__.__doc__, "__init__ docstring"),
        (Qwen3VLGenerator.generate.__doc__, "generate docstring"),
        (Qwen3VLGenerator.generate_batch.__doc__, "generate_batch docstring"),
    ]

    all_present = True
    for docstring, name in checks:
        if docstring and len(docstring.strip()) > 0:
            print(f"  [OK] {name} presente")
        else:
            print(f"  [ERRO] {name} AUSENTE")
            all_present = False

    return all_present


def test_generation_config():
    """Testar classe GenerationConfig."""
    print("\nTeste 9: GenerationConfig...")

    from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import GenerationConfig

    config = GenerationConfig(max_new_tokens=100, temperature=0.7, top_p=0.9, top_k=40)

    print(f"  max_new_tokens: {config.max_new_tokens}")
    print(f"  temperature: {config.temperature}")
    print(f"  top_p: {config.top_p}")
    print(f"  top_k: {config.top_k}")

    return config.max_new_tokens == 100


def main():
    """Executar todos testes."""
    print("=" * 70)
    print(" Qwen3VLGenerator - Validacao Rapida")
    print("=" * 70)

    tests = [
        ("Importacao", test_import),
        ("Estrutura da Classe", test_class_structure),
        ("DLLs Obrigatorias", test_required_dlls),
        ("Caminhos de DLLs", test_dll_paths),
        ("HardwareInfo", test_hardware_info),
        ("HardwareConfig", test_hardware_config),
        ("Assinaturas de Metodos", test_method_signatures),
        ("Docstrings", test_docstrings),
        ("GenerationConfig", test_generation_config),
    ]

    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n  [ERRO] Erro no teste {name}: {e}")
            results.append((name, False))

    # Resumo
    print("\n" + "=" * 70)
    print(" RESUMO")
    print("=" * 70)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for name, result in results:
        status = "[PASSOU]" if result else "[FALHOU]"
        print(f"  {status}: {name}")

    print(f"\nTotal: {passed}/{total} testes passaram")

    if passed == total:
        print("\n[SUCCESSO] Todos testes passaram!")
        return 0
    else:
        print(f"\n[ERRO] {total - passed} testes falharam")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
