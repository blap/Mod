#!/usr/bin/env python3
"""
Script de Análise de Fallbacks - plugins/

Analisa todos os fallbacks no código e categoriza por:
1. Fallbacks CRÍTICOS (devem ser mantidos)
2. Fallbacks OBSOLETOS (podem ser removidos)
3. Fallbacks DE DUPLICADOS (consolidar)

Foco da Fase 6:
- Remover fallbacks em plugins GPU que têm DLLs validadas
- Manter fallbacks apenas para carregamento de DLL
- Eliminar código morto
"""

import re
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).parent.parent
PLUGINS_DIR = ROOT / "src" / "inference_pio" / "plugins"

# Padrões para classificar fallbacks
CRITICAL_PATTERNS = [
    # Fallbacks de carregamento de DLL (essenciais)
    r"except OSError.*load",
    r"library not found.*fallback",
    r"DLL not available.*Python",
    r"SEM FALLBACK",  # Estes NÃO têm fallback - críticos
]

OBSOLETE_PATTERNS = [
    # Fallbacks de implementação (podem ser removidos se DLL validada)
    r"fallback CPU",
    r"CPU fallback",
    r"Python fallback",
    r"Python puro",
    r"implementação simplificada",
]

# Plugins GPU que devem ter ZERO fallbacks de implementação
GPU_PLUGINS = [
    "cuda",
    "cuda/sm61",
]

def analyze_fallbacks():
    """Analisar fallbacks em todos os plugins."""
    
    results = defaultdict(list)
    
    for py_file in PLUGINS_DIR.rglob("*.py"):
        # Ignorar __pycache__, backup, common_backup
        if "__pycache__" in str(py_file) or "common_backup" in str(py_file):
            continue
        
        rel_path = py_file.relative_to(PLUGINS_DIR)
        
        try:
            content = py_file.read_text(encoding='utf-8')
            lines = content.split('\n')
            
            for i, line in enumerate(lines, 1):
                # Verificar padrões críticos
                for pattern in CRITICAL_PATTERNS:
                    if re.search(pattern, line, re.IGNORECASE):
                        results['critical'].append({
                            'file': str(rel_path),
                            'line': i,
                            'content': line.strip(),
                            'pattern': pattern
                        })
                
                # Verificar padrões obsoletos
                for pattern in OBSOLETE_PATTERNS:
                    if re.search(pattern, line, re.IGNORECASE):
                        results['obsolete'].append({
                            'file': str(rel_path),
                            'line': i,
                            'content': line.strip(),
                            'pattern': pattern
                        })
        
        except Exception as e:
            print(f"Erro ao processar {py_file}: {e}")
    
    return results


def print_report(results):
    """Imprimir relatório de análise."""
    
    print("=" * 80)
    print("ANÁLISE DE FALLBACKS - plugins/")
    print("=" * 80)
    print()
    
    # Fallbacks Críticos
    print(f"FALLBACKS CRÍTICOS: {len(results['critical'])} ocorrências")
    print("-" * 80)
    print("Estes fallbacks são ESSENCIAIS e devem ser MANTIDOS:")
    print()
    
    # Agrupar por arquivo
    by_file = defaultdict(list)
    for item in results['critical']:
        by_file[item['file']].append(item)
    
    for file, items in sorted(by_file.items()):
        print(f"  {file}: {len(items)} ocorrências")
        for item in items[:3]:  # Mostrar primeiras 3
            print(f"    L{item['line']}: {item['content'][:70]}")
        if len(items) > 3:
            print(f"    ... e mais {len(items) - 3}")
        print()
    
    # Fallbacks Obsoletos
    print(f"FALLBACKS OBSOLETOS: {len(results['obsolete'])} ocorrências")
    print("-" * 80)
    print("Estes fallbacks PODEM SER REMOVIDOS se as DLLs estão validadas:")
    print()
    
    by_file = defaultdict(list)
    for item in results['obsolete']:
        by_file[item['file']].append(item)
    
    for file, items in sorted(by_file.items()):
        print(f"  {file}: {len(items)} ocorrências")
        for item in items[:3]:
            print(f"    L{item['line']}: {item['content'][:70]}")
        if len(items) > 3:
            print(f"    ... e mais {len(items) - 3}")
        print()


def main():
    """Função principal."""
    print()
    
    results = analyze_fallbacks()
    print_report(results)
    
    print()
    print("=" * 80)
    print("RECOMENDAÇÕES:")
    print("=" * 80)
    print()
    print("1. Fallbacks de carregamento de DLL: MANTER")
    print("   - try/except OSError ao carregar DLLs")
    print("   - Verificação se DLL foi carregada")
    print()
    print("2. Fallbacks de implementação em plugins GPU: REMOVER")
    print("   - CUDA plugin: DLLs validadas (SM_61)")
    print("   - Implementações Python podem ser removidas")
    print()
    print("3. Fallbacks em plugins CPU: AVALIAR")
    print("   - Manter se DLLs opcionais")
    print("   - Remover se DLLs obrigatórias")
    print()
    print("4. Código em common_backup/: DELETAR")
    print("   - Diretório de backup não é mais necessário")
    print()
    
    return 0


if __name__ == '__main__':
    exit(main())
