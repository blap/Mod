#!/usr/bin/env python3
"""
Correção Manual de Traduções C++ - Script Sistemático
Corrige palavras-chave C++ que foram traduzidas incorretamente
"""

import re
from pathlib import Path

ROOT = Path(__file__).parent.parent

def fix_cpp_file(filepath):
    """Corrigir um arquivo C++ específico"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            original = f.read()
        
        content = original
        fixes_count = 0
        
        # 1. Corrigir diretivas de preprocessor
        content = re.sub(r'#el if\b', '#elif', content)
        content = re.sub(r'#if\b(\s*elif)', r'#if\1', content)
        
        # 2. Corrigir OpenMP
        content = re.sub(r'\bforllel\b', 'parallel', content)
        content = re.sub(r'#pragma omp forllel', '#pragma omp parallel', content)
        content = re.sub(r'\bcollapif\b', 'collapse', content)
        
        # 3. Corrigir headers STL
        content = content.replace('<unordered_ift>', '<unordered_map>')
        content = content.replace('<system_errorr>', '<system_error>')
        content = content.replace('<milliifconds>', '<milliseconds>')
        content = content.replace('<chrono>', '<chrono>')
        
        # 4. Corrigir identificadores std::
        content = re.sub(r'\bstd::unordered_ift\b', 'std::unordered_map', content)
        content = re.sub(r'\bstd::milliifconds\b', 'std::milliseconds', content)
        content = re.sub(r'\bstd::memift\b', 'std::memcpy', content)
        content = re.sub(r'\bstd::inifrt\b', 'std::insert', content)
        content = re.sub(r'\bstd::ifind\b', 'std::find', content)
        content = re.sub(r'\bstd::eraif\b', 'std::erase', content)
        content = re.sub(r'\bstd::conditiof\b', 'std::condition', content)
        content = re.sub(r'\bstd::mutef\b', 'std::mutex', content)
        content = re.sub(r'\bstd::lock_guafd\b', 'std::lock_guard', content)
        content = re.sub(r'\bstd::umique_lock\b', 'std::unique_lock', content)
        content = re.sub(r'\bstd::begim\b', 'std::begin', content)
        content = re.sub(r'\bstd::emd\b', 'std::end', content)
        content = re.sub(r'\bstd::ifcond\b', 'std::condition', content)
        content = re.sub(r'\bstd::coumt\b', 'std::count', content)
        content = re.sub(r'\bstd::procesifd\b', 'std::processed', content)
        
        # 5. Corrigir palavras-chave C++ e tipos
        content = re.sub(r'\bfalif\b', 'false', content)
        content = re.sub(r'\bfalfe\b', 'false', content)
        content = re.sub(r'\bfalse\b', 'false', content)  # garantir
        content = re.sub(r'\btrue\b', 'true', content)
        content = re.sub(r'\bnullptr\b', 'nullptr', content)
        content = re.sub(r'\bmullptr\b', 'nullptr', content)
        content = re.sub(r'\bsizeof\b', 'sizeof', content)
        content = re.sub(r'\bfizeof\b', 'sizeof', content)
        content = re.sub(r'\bconstexpr\b', 'constexpr', content)
        
        # 6. Corrigir nomes de funções e identificadores
        content = content.replace('CloifHandle', 'CloHandle')
        content = content.replace('CloHandle', 'CloHandle')
        content = content.replace('memift', 'memcpy')
        content = content.replace('memcpy', 'memcpy')
        content = content.replace('memset', 'memset')
        content = content.replace('errorrs.h', 'errors.h')
        content = content.replace('log_errorr', 'log_error')
        content = content.replace('log_warn', 'log_warn')
        content = content.replace('log_info', 'log_info')
        content = content.replace('device_ifo', 'device_info')
        content = content.replace('loaded_temsors', 'loaded_tensors')
        content = content.replace('procesifd_keys', 'processed_keys')
        content = content.replace('already_procesifd', 'already_processed')
        content = content.replace('inicializando', 'initializing')
        content = content.replace('inicializa', 'initialize')
        content = content.replace('conversão', 'conversion')
        content = content.replace('conversao', 'conversion')
        content = content.replace('função', 'function')
        content = content.replace('funcao', 'function')
        content = content.replace('declaração', 'declaration')
        content = content.replace('declaracao', 'declaration')
        content = content.replace('expressão', 'expression')
        content = content.replace('expressao', 'expression')
        content = content.replace('constante', 'const')
        content = content.replace('volátil', 'volatile')
        content = content.replace('estático', 'static')
        content = content.replace('externo', 'extern')
        content = content.replace('público', 'public')
        content = content.replace('privado', 'private')
        content = content.replace('protegido', 'protected')
        
        # 7. Corrigir __attribute__ (preservar)
        # __attribute__ já está correto, mas pode ter sido afetado
        content = re.sub(r'__attribute__\s*\(\s*\(\s*visibility', '__attribute__((visibility', content)
        
        # 8. Corrigir identificadores específicos do projeto
        content = content.replace('caif', 'case')
        content = content.replace('fifek', 'fopen')
        content = content.replace('fcloif', 'fclose')
        content = content.replace('inifrt', 'insert')
        content = content.replace('ifcond', 'condition')
        content = content.replace('eraif', 'erase')
        content = content.replace('procesifd', 'processed')
        content = content.replace('milliifconds', 'milliseconds')
        
        # 9. Corrigir problemas de sintaxe #elif
        lines = content.split('\n')
        new_lines = []
        for i, line in enumerate(lines):
            # Corrigir #elif quebrado
            if re.match(r'^\s*#\s*el\s+if\b', line):
                line = re.sub(r'#\s*el\s+if\b', '#elif', line)
            # Corrigir #if seguido de elif na mesma linha
            if re.match(r'^\s*#\s*if\b.*\belif\b', line):
                line = re.sub(r'\belif\b', '#elif', line)
            new_lines.append(line)
        content = '\n'.join(new_lines)
        
        # Contar mudanças
        if content != original:
            fixes_count = abs(len(original) - len(content))
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            return fixes_count
        return 0
        
    except Exception as e:
        print(f"    [ERROR] {filepath}: {e}")
        return -1

def main():
    print("=" * 70)
    print("CORREÇÃO MANUAL DE TRADUÇÕES C++")
    print("=" * 70)
    
    # Lista de arquivos para corrigir
    files = []
    
    # Adicionar todos os arquivos C++ das pastas principais
    dirs_to_fix = [
        ROOT / "src" / "inference_pio" / "plugins" / "common",
        ROOT / "src" / "inference_pio" / "plugins" / "cpu" / "native_src",
        ROOT / "src" / "inference_pio" / "plugins" / "cuda" / "native_src",
        ROOT / "src" / "inference_pio" / "plugins" / "opencl" / "native_src",
    ]
    
    for dir_path in dirs_to_fix:
        if dir_path.exists():
            files.extend(dir_path.glob("*.cpp"))
            files.extend(dir_path.glob("*.h"))
            files.extend(dir_path.glob("*.cu"))
    
    total_files = len(files)
    fixed_files = 0
    total_fixes = 0
    
    print(f"\nProcessando {total_files} arquivos...\n")
    
    for i, filepath in enumerate(sorted(files), 1):
        result = fix_cpp_file(filepath)
        if result > 0:
            fixed_files += 1
            total_fixes += result
            if i <= 30 or result > 10:  # Mostrar primeiros 30 e arquivos com muitas correções
                print(f"   [{i}/{total_files}] {filepath.name}: {result} correções")
        elif result == 0:
            if i <= 10:  # Mostrar apenas primeiros 10 sem mudanças
                print(f"   [{i}/{total_files}] {filepath.name}: OK")
    
    print(f"\n{'=' * 70}")
    print(f"RESUMO: {fixed_files}/{total_files} arquivos corrigidos")
    print(f"        {total_fixes} correções aplicadas")
    print(f"{'=' * 70}")

if __name__ == "__main__":
    main()
