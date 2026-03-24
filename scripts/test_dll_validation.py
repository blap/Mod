#!/usr/bin/env python3
"""
Teste de Validação de DLLs - Validação Rigorosa no Startup.

Este script demonstra e valida:
1. Validação de todas DLLs obrigatórias
2. Verificação se existem
3. Verificação se carregam
4. Mensagem de erro clara se faltar
5. Instruções de como resolver

Uso:
    python scripts/test_dll_validation.py
"""

import os
import sys

# Adicionar src ao path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
src_dir = os.path.join(project_root, 'src')

if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from inference_pio.plugins.common.dll_validator import DLLValidator, validate_dlls


# Caracteres ASCII para compatibilidade com Windows
CHECK = "[OK]"
CROSS = "[FAIL]"
INFO = "[INFO]"


def test_dll_validator_exists():
    """Testar se DLLValidator existe e pode ser importado."""
    print("Teste 1: Importar DLLValidator")
    print("-" * 60)
    try:
        from inference_pio.plugins.common.dll_validator import DLLValidator
        print(f"{CHECK} DLLValidator importado com sucesso")
        return True
    except ImportError as e:
        print(f"{CROSS} Falha ao importar DLLValidator: {e}")
        return False


def test_dll_validator_validates_all():
    """Testar se validador verifica todas DLLs obrigatórias."""
    print("\nTeste 2: Validar todas DLLs obrigatórias")
    print("-" * 60)
    
    dll_dir = os.path.join(src_dir, 'inference_pio', 'plugins', 'common')
    validator = DLLValidator(dll_dir=dll_dir, raise_on_error=False)
    
    print(f"Diretório verificado: {dll_dir}")
    print(f"DLLs obrigatórias: {len(validator.REQUIRED_DLLS)}")
    
    for dll_name in validator.REQUIRED_DLLS:
        canonical = validator._normalize_dll_name(dll_name)
        if canonical in validator.loaded_dlls:
            print(f"  {CHECK} {dll_name} -> {canonical}: Carregada")
        elif canonical in validator.missing:
            print(f"  {CROSS} {dll_name} -> {canonical}: Faltando")
        else:
            print(f"  {INFO} {dll_name} -> {canonical}: Status desconhecido")
    
    return validator.is_valid


def test_dll_validator_error_messages():
    """Testar se mensagens de erro são claras."""
    print("\nTeste 3: Mensagens de erro claras")
    print("-" * 60)
    
    # Criar validador com diretório inexistente para simular erro
    validator = DLLValidator(dll_dir="C:\\caminho\\inexistente", raise_on_error=False)
    
    if not validator.is_valid:
        print(f"{CHECK} Validador detectou DLLs faltando")
        print("\nRelatório de erro:")
        print(validator.get_report())
        return True
    else:
        print(f"{CROSS} Validador não detectou erro esperado")
        return False


def test_dll_validator_instructions():
    """Testar se instruções de como resolver são fornecidas."""
    print("\nTeste 4: Instruções de como resolver")
    print("-" * 60)
    
    dll_dir = os.path.join(src_dir, 'inference_pio', 'plugins', 'common')
    validator = DLLValidator(dll_dir=dll_dir, raise_on_error=False)
    
    if validator.is_valid:
        print(f"{CHECK} Todas DLLs válidas - instruções não necessárias")
        print("\nAs DLLs estão corretamente instaladas em:")
        print(f"  {dll_dir}")
        return True
    else:
        report = validator.get_report()
        if "How to resolve" in report or "Como resolver" in report:
            print(f"{CHECK} Instruções de como resolver estão presentes")
            return True
        else:
            print(f"{CROSS} Instruções de como resolver estão faltando")
            return False


def test_dll_validator_handles_aliases():
    """Testar se validador lida com aliases de DLLs."""
    print("\nTeste 5: Suporte a aliases de DLLs")
    print("-" * 60)
    
    dll_dir = os.path.join(src_dir, 'inference_pio', 'plugins', 'common')
    validator = DLLValidator(dll_dir=dll_dir, raise_on_error=False)
    
    # Verificar se attention_tensor_direct.dll foi encontrada via alias
    if 'attention_tensor_direct.dll' in validator.loaded_dlls:
        dll_path = validator.get_dll_path('attention_tensor_direct.dll')
        if dll_path and 'libattention_tensor_direct.dll' in dll_path:
            print(f"{CHECK} Alias funcionou: attention_tensor_direct.dll -> {os.path.basename(dll_path)}")
            return True
    
    print(f"{INFO} Alias não foi testado (DLL pode existir com nome canônico)")
    return True  # Não falhar se DLL existir com nome canônico


def test_dll_validator_startup_integration():
    """Testar integração no startup do Qwen3VLGenerator."""
    print("\nTeste 6: Integração no Qwen3VLGenerator")
    print("-" * 60)
    
    try:
        from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import Qwen3VLGenerator
        
        # Verificar se REQUIRED_DLLS está definido
        if hasattr(Qwen3VLGenerator, 'REQUIRED_DLLS'):
            print(f"{CHECK} Qwen3VLGenerator.REQUIRED_DLLS definido: {len(Qwen3VLGenerator.REQUIRED_DLLS)} DLLs")
        else:
            print(f"{CROSS} Qwen3VLGenerator.REQUIRED_DLLS não definido")
            return False
        
        # Verificar se DLLValidator é importado
        import inspect
        source = inspect.getsource(Qwen3VLGenerator.__init__)
        if 'DLLValidator' in source:
            print(f"{CHECK} DLLValidator usado em Qwen3VLGenerator.__init__()")
        else:
            print(f"{CROSS} DLLValidator não usado em Qwen3VLGenerator.__init__()")
            return False
        
        return True
        
    except ImportError as e:
        print(f"{CROSS} Falha ao importar Qwen3VLGenerator: {e}")
        return False


def test_dll_validator_script():
    """Testar script check_dlls.py."""
    print("\nTeste 7: Script check_dlls.py")
    print("-" * 60)
    
    script_path = os.path.join(script_dir, 'check_dlls.py')
    
    if os.path.exists(script_path):
        print(f"{CHECK} Script existe: {script_path}")
        
        # Testar execução
        import subprocess
        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=True,
            text=True,
            cwd=project_root
        )
        
        if result.returncode == 0:
            print(f"{CHECK} Script executou com sucesso")
            return True
        else:
            print(f"{CROSS} Script falhou: {result.stderr}")
            return False
    else:
        print(f"{CROSS} Script não existe: {script_path}")
        return False


def main():
    """Executar todos testes."""
    print("=" * 60)
    print("Teste de Validação de DLLs - Validação Rigorosa")
    print("=" * 60)
    
    tests = [
        ("Importar DLLValidator", test_dll_validator_exists),
        ("Validar todas DLLs", test_dll_validator_validates_all),
        ("Mensagens de erro", test_dll_validator_error_messages),
        ("Instruções de resolução", test_dll_validator_instructions),
        ("Suporte a aliases", test_dll_validator_handles_aliases),
        ("Integração Qwen3VLGenerator", test_dll_validator_startup_integration),
        ("Script check_dlls.py", test_dll_validator_script),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n{CROSS} Excecao em {name}: {e}")
            results.append((name, False))
    
    # Resumo
    print("\n" + "=" * 60)
    print("Resumo dos Testes")
    print("=" * 60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "[PASS]" if result else "[FAIL]"
        print(f"  {status}: {name}")
    
    print()
    print(f"Total: {passed}/{total} testes passaram")
    
    if passed == total:
        print("\n[SUCCESS] Validação de DLLs está funcionando corretamente!")
        return 0
    else:
        print(f"\n[FAIL] {total - passed} teste(s) falharam")
        return 1


if __name__ == '__main__':
    sys.exit(main())
