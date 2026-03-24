#!/usr/bin/env python3
"""
DLL Validator - Script de verificação detalhada de DLLs.

Uso:
    python scripts/check_dlls.py [--verbose] [--report]

Opções:
    --verbose   Exibir logs detalhados
    --report    Exibir relatório completo
    --help      Mostrar esta ajuda

Este script verifica todas as DLLs obrigatórias e exibe um relatório
detalhado com o status de cada uma.
"""

import os
import sys
import argparse
import logging

# Adicionar src ao path para importar inference_pio
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
src_dir = os.path.join(project_root, 'src')

if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from inference_pio.plugins.common.dll_validator import DLLValidator, validate_dlls


def setup_logging(verbose: bool):
    """Configurar logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(levelname)s: %(message)s'
    )


def print_dll_status(validator: DLLValidator) -> bool:
    """
    Imprimir status das DLLs.

    Args:
        validator: DLLValidator com resultados

    Returns:
        True se todas DLLs válidas
    """
    print("=" * 60)
    print("DLL Validator - Verificação de DLLs Obrigatórias")
    print("=" * 60)
    print(f"Diretório verificado: {validator.dll_dir}")
    print()

    # Obter lista de DLLs canônicas únicas
    canonical_dlls = []
    seen = set()
    for dll_name in validator.REQUIRED_DLLS:
        canonical = validator._normalize_dll_name(dll_name)
        if canonical not in seen:
            canonical_dlls.append(canonical)
            seen.add(canonical)

    # Exibir status de cada DLL canônica
    for dll_name in canonical_dlls:
        if dll_name in validator.missing:
            print(f"[FAIL] {dll_name} - Arquivo não encontrado")
        elif dll_name in [item[0] for item in validator.failed_load]:
            error_msg = next(item[1] for item in validator.failed_load if item[0] == dll_name)
            print(f"[FAIL] {dll_name} - Falha ao carregar: {error_msg}")
        elif dll_name in [(item[0], item[1]) for item in validator.failed_functions]:
            funcs = [item[2] for item in validator.failed_functions if item[0] == dll_name]
            print(f"[FAIL] {dll_name} - Funções faltando: {', '.join(funcs)}")
        else:
            dll_path = validator.get_dll_path(dll_name)
            print(f"[OK]   {dll_name}")
            if dll_path:
                print(f"       Caminho: {dll_path}")

    print()

    # Resumo
    success_count = len(canonical_dlls) - len(validator.missing) - len(set(item[0] for item in validator.failed_load))
    total = len(canonical_dlls)

    if validator.is_valid:
        print(f"SUCESSO: {success_count}/{total} DLLs encontradas e carregadas com sucesso!")
        return True
    else:
        print(f"ERRO: {total - success_count} DLL(s) falharam na validação")
        print()

        if validator.missing:
            print("Arquivos faltando:")
            for dll in validator.missing:
                print(f"  - {dll}")
            print()

        if validator.failed_load:
            print("Falha ao carregar:")
            for dll_name, error_msg in validator.failed_load:
                print(f"  - {dll_name} ({error_msg})")
            print()

        if validator.failed_functions:
            print("Funções faltando:")
            for dll_name, func_name, error_msg in validator.failed_functions:
                print(f"  - {dll_name}: {func_name} ({error_msg})")
            print()

        print("Como resolver:")
        print("  1. Compile as DLLs faltantes: python scripts/build_dlls.py")
        print(f"  2. Certifique-se que todas DLLs estão em: {validator.dll_dir}")
        print("  3. Verifique se o build do C++ completou com sucesso")
        print("  4. Instale o Visual C++ Redistributable mais recente")
        print()
        print("=" * 60)
        return False


def print_full_report(validator: DLLValidator):
    """
    Imprimir relatório completo.

    Args:
        validator: DLLValidator com resultados
    """
    print()
    print(validator.get_report())


def main():
    """Executar verificação de DLLs."""
    parser = argparse.ArgumentParser(
        description='Verificar DLLs obrigatórias do inference_pio'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Exibir logs detalhados'
    )
    parser.add_argument(
        '--report', '-r',
        action='store_true',
        help='Exibir relatório completo'
    )
    parser.add_argument(
        '--dll-dir',
        type=str,
        default=None,
        help='Diretório das DLLs (default: plugins/common)'
    )

    args = parser.parse_args()

    # Configurar logging
    setup_logging(args.verbose)

    # Determinar diretório das DLLs
    dll_dir = args.dll_dir
    if dll_dir is None:
        dll_dir = os.path.join(src_dir, 'inference_pio', 'plugins', 'common')

    # Criar validador sem levantar erro
    validator = DLLValidator(dll_dir=dll_dir, raise_on_error=False)

    # Exibir status
    success = print_dll_status(validator)

    # Exibir relatório completo se solicitado
    if args.report:
        print_full_report(validator)

    # Retornar código de saída apropriado
    return 0 if success else 1


if __name__ == '__main__':
    sys.exit(main())
