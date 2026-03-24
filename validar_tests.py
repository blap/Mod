#!/usr/bin/env python3
"""
Validador de Testes - Verifica conformidade com nova estrutura.

Regras:
1. Zero imports de numpy/pytest em testes de produção
2. Zero imports de plugins.common (agora plugins autocontidos)
3. Zero FlashAttention v4 (usar v1/v2/v3)
4. Usar unittest (não pytest)

Exceções:
- Testes dentro de plugins/common/ podem importar de plugins.common
  (são testes DOS wrappers, não testes USANDO wrappers)
- Scripts de validação (validate_*.py) podem importar de plugins.common
  (são scripts utilitários, não testes unitários de produção)

Usage:
    python validar_tests.py
"""

import ast
from pathlib import Path
from typing import List, Tuple


def check_test_file(file_path: Path) -> List[str]:
    """
    Verificar um arquivo de teste em busca de violações.
    
    Args:
        file_path: Path do arquivo de teste
        
    Returns:
        Lista de violações encontradas
    """
    violations = []
    
    # Exceção: testes dentro de plugins/common podem importar de plugins.common
    # (são testes DOS wrappers, não testes USANDO wrappers)
    if 'plugins' in str(file_path) and 'common' in str(file_path):
        return []
    
    # Exceção: scripts de validação (validate_*.py) podem importar de plugins.common
    # (são scripts utilitários, não testes unitários de produção)
    if file_path.name.startswith('validate_'):
        return []
    
    try:
        content = file_path.read_text(encoding='utf-8')
        tree = ast.parse(content)
        
        for node in ast.walk(tree):
            # Verificar imports proibidos: numpy
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in ('numpy', 'pytest', 'torch'):
                        violations.append(
                            f'{file_path}:{node.lineno} - import proibido: {alias.name}'
                        )
            
            # Verificar from imports proibidos
            if isinstance(node, ast.ImportFrom):
                module = node.module or ''
                
                # Zero numpy/pytest/torch
                if module.split('.')[0] in ('numpy', 'pytest', 'torch'):
                    violations.append(
                        f'{file_path}:{node.lineno} - from import proibido: {module}'
                    )
                
                # Zero plugins.common (agora plugins autocontidos)
                if 'plugins.common' in module:
                    violations.append(
                        f'{file_path}:{node.lineno} - plugins.common eliminado: {module}'
                    )
                
                # Zero FlashAttention v4
                if 'v4' in module.lower() or 'flash_attention_v4' in module.lower():
                    violations.append(
                        f'{file_path}:{node.lineno} - FlashAttention v4 removido: {module}'
                    )
            
            # Verificar chamadas pytest (mesmo sem import direto)
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute):
                    if node.func.attr in ('fixture', 'mark', 'parametrize'):
                        violations.append(
                            f'{file_path}:{node.lineno} - pytest.{node.func.attr}() detectado'
                        )
        
        # Verificar uso de pytest.raises (padrão comum)
        if 'pytest.raises' in content:
            violations.append(f'{file_path} - pytest.raises detectado (usar assertRaises)')
        
        # Verificar uso de pytest.fixture
        if '@pytest.fixture' in content:
            violations.append(f'{file_path} - @pytest.fixture detectado')
        
    except SyntaxError as e:
        violations.append(f'{file_path} - Erro de sintaxe: {e}')
    except Exception as e:
        violations.append(f'{file_path} - Erro inesperado: {e}')
    
    return violations


def validate_all_tests(root_dir: Path) -> Tuple[List[str], int]:
    """
    Validar todos os arquivos de teste.
    
    Args:
        root_dir: Diretório raiz para busca
        
    Returns:
        Tupla (lista de violações, total de arquivos verificados)
    """
    violations = []
    total_files = 0
    
    # Padrões de arquivos de teste
    test_patterns = [
        '**/test_*.py',
        '**/tests/**/*.py',
        '**/plugins/**/tests/**/*.py',
    ]
    
    checked_files = set()
    
    for pattern in test_patterns:
        for file_path in root_dir.glob(pattern):
            # Ignorar diretórios build, .pytest_cache, __pycache__
            if any(part in str(file_path) for part in [
                'build/', '__pycache__', '.pytest_cache', 
                'node_modules/', 'htmlcov/'
            ]):
                continue
            
            # Ignorar arquivos __init__.py e de configuração
            if file_path.name in ('__init__.py', 'conftest.py', 'constants.py', 'base.py'):
                continue
            
            # Ignorar testes dentro de plugins/common (são testes DOS wrappers)
            if 'plugins' in str(file_path) and 'common' in str(file_path):
                continue
            
            # Ignorar scripts de validação (validate_*.py)
            if file_path.name.startswith('validate_'):
                continue
            
            # Evitar duplicatas
            if file_path in checked_files:
                continue
            
            checked_files.add(file_path)
            total_files += 1
            
            file_violations = check_test_file(file_path)
            violations.extend(file_violations)
    
    return violations, total_files


def main():
    """Executar validação."""
    print("=" * 70)
    print("VALIDADOR DE TESTES - Conformidade com Nova Estrutura")
    print("=" * 70)
    
    # Diretório raiz do projeto
    root_dir = Path(__file__).parent / 'src' / 'inference_pio'
    
    if not root_dir.exists():
        print(f"❌ Diretório não encontrado: {root_dir}")
        return 1
    
    print(f"\n📁 Escaneando: {root_dir}")
    print("=" * 70)
    
    violations, total_files = validate_all_tests(root_dir)
    
    # Relatório
    print(f"\n📊 Total de arquivos verificados: {total_files}")
    print(f"❌ Total de violações: {len(violations)}")
    
    if violations:
        print("\n" + "=" * 70)
        print("VIOLAÇÕES ENCONTRADAS:")
        print("=" * 70)
        
        # Agrupar por tipo
        by_type = {
            'numpy': [],
            'pytest': [],
            'torch': [],
            'plugins.common': [],
            'FlashAttention v4': [],
            'outros': [],
        }
        
        for v in violations:
            if 'numpy' in v.lower():
                by_type['numpy'].append(v)
            elif 'pytest' in v.lower():
                by_type['pytest'].append(v)
            elif 'torch' in v.lower():
                by_type['torch'].append(v)
            elif 'plugins.common' in v:
                by_type['plugins.common'].append(v)
            elif 'v4' in v.lower() or 'flash_attention' in v.lower():
                by_type['FlashAttention v4'].append(v)
            else:
                by_type['outros'].append(v)
        
        # Mostrar resumo por tipo
        for type_name, type_violations in by_type.items():
            if type_violations:
                print(f"\n📌 {type_name}: {len(type_violations)} violação(ões)")
                for v in type_violations[:5]:  # Mostrar apenas primeiras 5
                    print(f"   {v}")
                if len(type_violations) > 5:
                    print(f"   ... e mais {len(type_violations) - 5}")
        
        print("\n" + "=" * 70)
        print("❌ VALIDAÇÃO FALHOU - Violações precisam ser corrigidas")
        print("=" * 70)
        return 1
    
    else:
        print("\n" + "=" * 70)
        print("✅ VALIDAÇÃO PASSOU - Todos os testes estão conformes!")
        print("=" * 70)
        return 0


if __name__ == '__main__':
    exit(main())
