#!/usr/bin/env python3
"""
Script para corrigir warnings do flake8 (F541, F841, E741, E303)
"""

import re
from pathlib import Path


def fix_f541_fstring(content: str, line_num: int) -> tuple[str, bool]:
    """Corrige F541: f-string sem placeholders"""
    lines = content.split('\n')
    if line_num > len(lines):
        return content, False
    
    line = lines[line_num - 1]
    
    # Verifica se é uma f-string
    match = re.search(r'f(["\'])(.*?)(?<!\\)\1', line)
    if not match:
        return content, False
    
    fstring_content = match.group(2)
    
    # Verifica se tem placeholders ({...})
    if '{' not in fstring_content:
        # Remove o prefixo 'f'
        fixed_line = line.replace('f"', '"', 1).replace("f'", "'", 1)
        lines[line_num - 1] = fixed_line
        return '\n'.join(lines), True
    
    return content, False


def fix_f841_unused_var(content: str, line_num: int, var_name: str) -> tuple[str, bool]:
    """Corrige F841: variável local não usada"""
    lines = content.split('\n')
    if line_num > len(lines):
        return content, False
    
    line = lines[line_num - 1]
    
    # Para variáveis de contexto em testes ou variáveis intencionais, usar _
    # Para variáveis de exceção, manter como está (às vezes necessário para debugging)
    if var_name in ['e', 'ex', 'exc']:
        # Variáveis de exceção - adicionar _ prefix para indicar que é intencional
        # ou usar `# noqa: F841`
        lines[line_num - 1] = line + f"  # noqa: F841"
        return '\n'.join(lines), True
    
    # Para outras variáveis, renomear para _var ou remover
    # Estratégia: prefixar com underscore para indicar que é intencional
    if re.search(rf'\b{var_name}\s*=', line):
        # Renomear para _var
        fixed_line = re.sub(rf'\b({var_name})\s*=', r'_\1 =', line)
        lines[line_num - 1] = fixed_line
        return '\n'.join(lines), True
    
    return content, False


def fix_e741_ambiguous_var(content: str, line_num: int, var_name: str) -> tuple[str, bool]:
    """Corrige E741: nome de variável ambíguo (l, O, I)"""
    lines = content.split('\n')
    if line_num > len(lines):
        return content, False
    
    line = lines[line_num - 1]
    
    # Mapeamento de nomes ambíguos para nomes claros
    replacements = {
        'l': 'line',
        'O': 'output',
        'I': 'index',
    }
    
    if var_name in replacements:
        new_name = replacements[var_name]
        # Substituir apenas o nome da variável no contexto apropriado
        # Evitar substituir dentro de strings ou comentários
        fixed_line = re.sub(rf'\b{re.escape(var_name)}\b', new_name, line)
        lines[line_num - 1] = fixed_line
        return '\n'.join(lines), True
    
    return content, False


def fix_e303_blank_lines(content: str, line_num: int) -> tuple[str, bool]:
    """Corrige E303: muitas linhas em branco"""
    lines = content.split('\n')
    if line_num > len(lines):
        return content, False
    
    # Contar linhas em branco antes da linha atual
    blank_count = 0
    for i in range(line_num - 2, -1, -1):
        if lines[i].strip() == '':
            blank_count += 1
        else:
            break
    
    if blank_count > 2:
        # Remover linhas em branco extras (manter no máximo 2)
        excess = blank_count - 2
        start_idx = line_num - 1 - blank_count
        for _ in range(excess):
            if start_idx < len(lines) and lines[start_idx].strip() == '':
                lines.pop(start_idx)
        return '\n'.join(lines), True
    
    return content, False


def parse_warning_line(line: str) -> dict | None:
    """Parse uma linha de warning do flake8"""
    # Formato: path:line:col: code message
    match = re.match(r'^(.+):(\d+):(\d+):\s+(\w+)\s+(.*)$', line.strip())
    if not match:
        return None
    
    return {
        'path': match.group(1),
        'line': int(match.group(2)),
        'col': int(match.group(3)),
        'code': match.group(4),
        'message': match.group(5),
    }


def extract_var_name(message: str) -> str | None:
    """Extrai nome da variável da mensagem de warning"""
    # F841: "local variable 'var_name' is assigned to but never used"
    match = re.search(r"'(\w+)'", message)
    if match:
        return match.group(1)
    
    # E741: "ambiguous variable name 'l'"
    match = re.search(r"'(\w+)'", message)
    if match:
        return match.group(1)
    
    return None


def fix_file(file_path: str, warnings: list[dict]) -> tuple[int, int]:
    """Aplica todas as correções em um arquivo"""
    path = Path(file_path)
    if not path.exists():
        return 0, 0
    
    try:
        content = path.read_text(encoding='utf-8')
    except Exception as e:
        print(f"  Erro ao ler {file_path}: {e}")
        return 0, 0
    
    original_content = content
    fixed_count = 0
    skipped_count = 0
    
    # Ordenar warnings por linha em ordem decrescente para evitar problemas de offset
    # quando modificamos o conteúdo
    sorted_warnings = sorted(warnings, key=lambda w: w['line'], reverse=True)
    
    for warning in sorted_warnings:
        code = warning['code']
        line_num = warning['line']
        message = warning['message']
        
        if code == 'F541':
            content, fixed = fix_f541_fstring(content, line_num)
            if fixed:
                fixed_count += 1
            else:
                skipped_count += 1
        
        elif code == 'F841':
            var_name = extract_var_name(message)
            if var_name:
                content, fixed = fix_f841_unused_var(content, line_num, var_name)
                if fixed:
                    fixed_count += 1
                else:
                    skipped_count += 1
            else:
                skipped_count += 1
        
        elif code == 'E741':
            var_name = extract_var_name(message)
            if var_name:
                content, fixed = fix_e741_ambiguous_var(content, line_num, var_name)
                if fixed:
                    fixed_count += 1
                else:
                    skipped_count += 1
            else:
                skipped_count += 1
        
        elif code == 'E303':
            content, fixed = fix_e303_blank_lines(content, line_num)
            if fixed:
                fixed_count += 1
            else:
                skipped_count += 1
    
    if content != original_content:
        try:
            path.write_text(content, encoding='utf-8')
            print(f"  ✓ {file_path}: {fixed_count} corrigidos, {skipped_count} ignorados")
        except Exception as e:
            print(f"  ✗ Erro ao escrever {file_path}: {e}")
            return 0, skipped_count
    else:
        if skipped_count > 0:
            print(f"  ⚠ {file_path}: {skipped_count} não puderam ser corrigidos automaticamente")
    
    return fixed_count, skipped_count


def main():
    # Ler lista de warnings
    warnings_file = Path(__file__).parent.parent / 'warnings_list.txt'
    if not warnings_file.exists():
        print(f"Arquivo de warnings não encontrado: {warnings_file}")
        return
    
    warnings_text = warnings_file.read_text(encoding='utf-8')
    
    # Parse warnings
    warnings_by_file: dict[str, list[dict]] = {}
    for line in warnings_text.strip().split('\n'):
        warning = parse_warning_line(line)
        if warning:
            file_path = warning['path']
            if file_path not in warnings_by_file:
                warnings_by_file[file_path] = []
            warnings_by_file[file_path].append(warning)
    
    print(f"Total de arquivos com warnings: {len(warnings_by_file)}")
    print(f"Total de warnings: {sum(len(w) for w in warnings_by_file.values())}\n")
    
    # Corrigir cada arquivo
    total_fixed = 0
    total_skipped = 0
    
    for file_path, warnings in sorted(warnings_by_file.items()):
        fixed, skipped = fix_file(file_path, warnings)
        total_fixed += fixed
        total_skipped += skipped
    
    print(f"\n{'='*60}")
    print(f"Total corrigido: {total_fixed}")
    print(f"Total ignorado: {total_skipped}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
