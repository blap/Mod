#!/usr/bin/env python3
"""
Script para verificar imports restantes de plugins/common/ no código fonte.
Este script deve ser executado ANTES de deletar o diretório plugins/common/.

Retorna:
- Lista de arquivos que ainda importam de plugins.common
- Contagem total de imports
- Status: SEGURO para deletar ou BLOQUEADO
"""

import os
import re
from pathlib import Path

def verify_common_imports(root_dir):
    """Verifica imports de plugins.common no código fonte."""
    
    # Padrões para detectar imports de plugins.common
    patterns = [
        r'from\s+inference_pio\.plugins\.common\s+import',
        r'import\s+inference_pio\.plugins\.common',
        r'from\s+\.\.common\s+import',
        r'from\s+plugins\.common\s+import',
    ]
    
    compiled_patterns = [re.compile(p) for p in patterns]
    
    # Diretórios para ignorar (build artifacts, cache, etc.)
    ignore_dirs = {
        '__pycache__',
        '.git',
        'build',
        'htmlcov',
        '.pytest_cache',
        'venv',
        '.venv',
        'node_modules',
        'dist',
        'egg-info',
    }
    
    # Arquivos para ignorar
    ignore_files = {
        'verify_common_imports.py',  # Este próprio script
        'eliminar_common.py',
        'eliminate_common.py',
        'migrate_common_imports.py',
        'delete_common_dir.py',
        'do_eliminate_common.py',
        'eliminar_common_final.py',
        'eliminate_common_final.py',
        'exec_eliminate_common.py',
        'executar_eliminação_common.py',
        'run_common_elimination.py',
        'validate_common_elimination.py',
        'check_common_status.py',
        'COMMON_ELIMINATION_STATUS.md',
        'COMMON_ELIMINATION_REPORT.md',
        'batch_copy_common.py',
        'update_common_imports.py',
        'migrate_plugins_common_final.py',
        'test_plugin_autocontido.py',  # Teste que valida ausência de imports
    }
    
    # Diretórios para ignorar (além de __pycache__, build, etc.)
    # Estes diretórios CONTÊM imports de plugins/common mas serão deletados ou são testes
    ignore_dir_patterns = {
        'plugins/common',  # O próprio diretório que será deletado
        'tests/plugins/common',  # Testes do plugins/common (serão atualizados ou deletados)
        'src/src',  # Caminho duplicado (artefato de cópia)
    }
    
    findings = []
    total_imports = 0
    
    root_path = Path(root_dir)
    
    for py_file in root_path.rglob('*.py'):
        # Verificar se deve ignorar
        if py_file.name in ignore_files:
            continue
        
        # Verificar se está em diretório ignorado
        parts = py_file.parts
        rel_path_str = str(py_file.relative_to(root_path)).replace('\\', '/')
        
        # Verificar padrões de diretórios ignorados
        # Usar verificação mais explícita
        should_ignore = False
        for pattern in ignore_dir_patterns:
            if pattern in rel_path_str:
                should_ignore = True
                break
        
        if should_ignore:
            continue
        
        # Verificar diretórios padrão ignorados
        if any(ignore_dir in parts for ignore_dir in ignore_dirs):
            continue
        
        # Ler arquivo e buscar imports
        try:
            content = py_file.read_text(encoding='utf-8', errors='ignore')
            file_imports = []
            
            for i, pattern in enumerate(compiled_patterns):
                matches = pattern.findall(content)
                if matches:
                    file_imports.extend(matches)
            
            if file_imports:
                rel_path = py_file.relative_to(root_path)
                findings.append({
                    'file': str(rel_path),
                    'imports': file_imports,
                    'count': len(file_imports)
                })
                total_imports += len(file_imports)
                
        except Exception as e:
            print(f"Erro ao ler {py_file}: {e}")
    
    return findings, total_imports


def main():
    """Função principal."""
    root_dir = Path(__file__).parent.parent
    
    print("=" * 70)
    print("VERIFICAÇÃO DE IMPORTS - plugins/common/")
    print("=" * 70)
    print()
    
    findings, total_imports = verify_common_imports(root_dir)
    
    if findings:
        print(f"❌ BLOQUEADO: {len(findings)} arquivo(s) com imports de plugins.common")
        print(f"   Total de {total_imports} import(s) encontrados")
        print()
        print("Arquivos que precisam ser atualizados:")
        print("-" * 70)
        
        for finding in sorted(findings, key=lambda x: x['count'], reverse=True):
            print(f"\n{finding['file']}")
            print(f"  Imports: {finding['count']}")
            unique_imports = list(set(finding['imports']))
            for imp in unique_imports[:5]:  # Mostrar únicos, max 5
                print(f"    - {imp}")
            if len(unique_imports) > 5:
                print(f"    ... e mais {len(unique_imports) - 5}")
        
        print()
        print("-" * 70)
        print("AÇÃO NECESSÁRIA: Migrar todos os imports antes de deletar common/")
        return 1
    else:
        print("✅ SEGURO PARA DELETAR: Zero imports de plugins/common encontrados")
        print()
        print("Nenhum arquivo no código fonte importa de plugins/common/")
        print("O diretório pode ser deletado com segurança.")
        return 0


if __name__ == '__main__':
    exit(main())
