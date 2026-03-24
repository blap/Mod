#!/usr/bin/env python3
"""
Zero External Dependencies Verification Script

Verifica se o projeto Inference-PIO possui ZERO dependências externas proibidas.
Varre todo diretório src/inference_pio/ em busca de imports proibidos.

Dependências Proibidas:
- numpy (np, import numpy)
- torch (import torch, from torch)
- pytest (import pytest, from pytest)
- pyopencl (import pyopencl, from pyopencl)
- pillow/PIL (import PIL, from PIL)
- transformers (import transformers, from transformers)
- scipy (import scipy, from scipy)
- pandas (import pandas, from pandas)

Ignora:
- build/
- __pycache__/
- .pyc files
- venv/

Exit Code:
- 0: Zero violações encontradas
- 1: Violações encontradas

Usage:
    python scripts/verify_zero_deps.py
    python scripts/verify_zero_deps.py --verbose
    python scripts/verify_zero_deps.py --json
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional


class Violation(NamedTuple):
    """Representa uma violação de dependência encontrada."""
    file_path: str
    line_number: int
    line_content: str
    dependency: str
    import_type: str  # 'import' ou 'from'


# Patterns regex para detectar imports proibidos
PROHIBITED_PATTERNS = {
    'numpy': [
        re.compile(r'^\s*import\s+numpy\b', re.IGNORECASE),
        re.compile(r'^\s*import\s+numpy\s+as\s+np\b', re.IGNORECASE),
        re.compile(r'^\s*from\s+numpy\s+import\b', re.IGNORECASE),
        re.compile(r'^\s*import\s+np\b(?!\s*#.*noqa)', re.IGNORECASE),  # import np (menos comum)
    ],
    'torch': [
        re.compile(r'^\s*import\s+torch\b', re.IGNORECASE),
        re.compile(r'^\s*from\s+torch\b', re.IGNORECASE),
    ],
    'pytest': [
        re.compile(r'^\s*import\s+pytest\b', re.IGNORECASE),
        re.compile(r'^\s*from\s+pytest\s+import\b', re.IGNORECASE),
    ],
    'pyopencl': [
        re.compile(r'^\s*import\s+pyopencl\b', re.IGNORECASE),
        re.compile(r'^\s*from\s+pyopencl\s+import\b', re.IGNORECASE),
    ],
    'PIL': [
        re.compile(r'^\s*import\s+PIL\b', re.IGNORECASE),
        re.compile(r'^\s*from\s+PIL\s+import\b', re.IGNORECASE),
        re.compile(r'^\s*from\s+PIL\b', re.IGNORECASE),
    ],
    'transformers': [
        re.compile(r'^\s*import\s+transformers\b', re.IGNORECASE),
        re.compile(r'^\s*from\s+transformers\s+import\b', re.IGNORECASE),
    ],
    'scipy': [
        re.compile(r'^\s*import\s+scipy\b', re.IGNORECASE),
        re.compile(r'^\s*from\s+scipy\s+import\b', re.IGNORECASE),
    ],
    'pandas': [
        re.compile(r'^\s*import\s+pandas\b', re.IGNORECASE),
        re.compile(r'^\s*from\s+pandas\s+import\b', re.IGNORECASE),
    ],
}

# Diretórios e arquivos para ignorar
IGNORE_DIRS = {
    'build',
    '__pycache__',
    'venv',
    '.venv',
    'env',
    '.env',
    'node_modules',
    '.git',
    'htmlcov',
    '.pytest_cache',
}

IGNORE_FILES = {
    '.pyc',
    '.pyo',
    '.so',
    '.dll',
    '.dylib',
}


def should_ignore_path(path: Path) -> bool:
    """Verifica se o caminho deve ser ignorado."""
    # Verificar partes do caminho
    for part in path.parts:
        if part in IGNORE_DIRS:
            return True
    
    # Verificar extensão do arquivo
    if path.suffix in IGNORE_FILES:
        return True
    
    return False


def scan_file(file_path: Path) -> List[Violation]:
    """
    Escanear um arquivo Python em busca de imports proibidos.
    
    Args:
        file_path: Caminho para o arquivo Python
        
    Returns:
        Lista de violações encontradas
    """
    violations = []
    
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()
    except (IOError, OSError) as e:
        # Arquivo não pode ser lido, ignorar
        return violations
    
    for line_num, line in enumerate(lines, start=1):
        # Ignorar comentários
        line_stripped = line.split('#')[0]
        
        for dependency, patterns in PROHIBITED_PATTERNS.items():
            for pattern in patterns:
                if pattern.search(line_stripped):
                    # Determinar tipo de import
                    import_type = 'from' if 'from' in line_stripped else 'import'
                    
                    violations.append(Violation(
                        file_path=str(file_path),
                        line_number=line_num,
                        line_content=line.rstrip(),
                        dependency=dependency,
                        import_type=import_type,
                    ))
                    break  # Não reportar múltiplas vezes para mesma linha
    
    return violations


def scan_directory(directory: Path) -> Dict[str, List[Violation]]:
    """
    Escanear recursivamente um diretório em busca de violações.
    
    Args:
        directory: Diretório raiz para escanear
        
    Returns:
        Dicionário mapeando caminhos de arquivo para suas violações
    """
    violations_by_file: Dict[str, List[Violation]] = {}
    
    for root, dirs, files in os.walk(directory):
        root_path = Path(root)
        
        # Filtrar diretórios ignorados in-place
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]
        
        for file in files:
            if not file.endswith('.py'):
                continue
            
            file_path = root_path / file
            
            # Verificar se deve ignorar
            if should_ignore_path(file_path):
                continue
            
            # Escanear arquivo
            file_violations = scan_file(file_path)
            
            if file_violations:
                violations_by_file[str(file_path)] = file_violations
    
    return violations_by_file


def format_violation(violation: Violation, verbose: bool = False) -> str:
    """Formatar uma violação para output."""
    output = []
    output.append(f"  Line {violation.line_number}: {violation.dependency} ({violation.import_type})")
    
    if verbose:
        output.append(f"    {violation.line_content}")
    
    return '\n'.join(output)


def format_report(
    violations_by_file: Dict[str, List[Violation]],
    verbose: bool = False,
    output_format: str = 'text'
) -> str:
    """
    Formatrar relatório de violações.
    
    Args:
        violations_by_file: Dicionário de violações por arquivo
        verbose: Incluir conteúdo das linhas
        output_format: Formato de output ('text' ou 'json')
        
    Returns:
        Relatório formatado
    """
    total_violations = sum(len(v) for v in violations_by_file.values())
    
    if output_format == 'json':
        # Formato JSON
        report_data = {
            'summary': {
                'total_files_with_violations': len(violations_by_file),
                'total_violations': total_violations,
            },
            'violations': []
        }
        
        for file_path, violations in sorted(violations_by_file.items()):
            for v in violations:
                report_data['violations'].append({
                    'file': v.file_path,
                    'line': v.line_number,
                    'dependency': v.dependency,
                    'type': v.import_type,
                    'content': v.line_content,
                })
        
        return json.dumps(report_data, indent=2)
    
    # Formato texto
    lines = []
    lines.append("=" * 80)
    lines.append("ZERO EXTERNAL DEPENDENCIES VERIFICATION REPORT")
    lines.append("=" * 80)
    lines.append("")
    lines.append(f"Scanned Directory: src/inference_pio/")
    lines.append(f"Files with Violations: {len(violations_by_file)}")
    lines.append(f"Total Violations: {total_violations}")
    lines.append("")
    
    # Contagem por dependência
    dep_counts: Dict[str, int] = {}
    for violations in violations_by_file.values():
        for v in violations:
            dep_counts[v.dependency] = dep_counts.get(v.dependency, 0) + 1
    
    if dep_counts:
        lines.append("Violations by Dependency:")
        lines.append("-" * 40)
        for dep, count in sorted(dep_counts.items()):
            lines.append(f"  {dep}: {count}")
        lines.append("")
    
    # Detalhes por arquivo
    if violations_by_file:
        lines.append("Detailed Violations:")
        lines.append("-" * 40)
        
        for file_path, violations in sorted(violations_by_file.items()):
            lines.append(f"\n{file_path}")
            lines.append(f"  ({len(violations)} violation(s))")
            
            for v in violations:
                lines.append(format_violation(v, verbose))
    
    lines.append("")
    lines.append("=" * 80)
    
    if total_violations == 0:
        lines.append("✅ 0 violations found - Zero External Dependencies Confirmed")
    else:
        lines.append(f"❌ {total_violations} violation(s) found - Action Required")
    
    lines.append("=" * 80)
    
    return '\n'.join(lines)


def main():
    """Função principal."""
    parser = argparse.ArgumentParser(
        description='Verify zero external dependencies in Inference-PIO project'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Show full line content for each violation'
    )
    parser.add_argument(
        '--json',
        action='store_true',
        help='Output in JSON format'
    )
    parser.add_argument(
        '--directory', '-d',
        type=str,
        default='src/inference_pio',
        help='Directory to scan (default: src/inference_pio)'
    )
    
    args = parser.parse_args()
    
    # Resolver caminho absoluto
    base_dir = Path(__file__).parent.parent
    scan_dir = base_dir / args.directory
    
    if not scan_dir.exists():
        print(f"Error: Directory not found: {scan_dir}", file=sys.stderr)
        sys.exit(1)
    
    # Escanear diretório
    violations_by_file = scan_directory(scan_dir)
    
    # Formatrar relatório
    report = format_report(
        violations_by_file,
        verbose=args.verbose,
        output_format='json' if args.json else 'text'
    )
    
    # Output
    print(report)
    
    # Exit code
    total_violations = sum(len(v) for v in violations_by_file.values())
    sys.exit(0 if total_violations == 0 else 1)


if __name__ == '__main__':
    main()
