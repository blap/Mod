#!/usr/bin/env python3
"""
Script de Revisão Manual de Traduções C++
Corrige APENAS traduções incorretas, preservando código válido
"""

import re
from pathlib import Path

ROOT = Path(__file__).parent.parent

def fix_file(filepath):
    """Corrigir um arquivo C++ específico"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        original = content
        fixes_count = 0
        
        # 1. Corrigir diretivas de preprocessor
        content = re.sub(r'#el if\b', '#elif', content)
        content = re.sub(r'\belif\b(?!\s*[:\d])', '#elif', content)
        
        # 2. Corrigir OpenMP
        content = re.sub(r'\bforllel\b', 'parallel', content)
        content = re.sub(r'#pragma omp forllel', '#pragma omp parallel', content)
        
        # 3. Corrigir headers
        content = content.replace('<unordered_ift>', '<unordered_map>')
        content = content.replace('<system_errorr>', '<system_error>')
        content = content.replace('<milliifconds>', '<milliseconds>')
        
        # 4. Corrigir std:: identifiers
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
        
        # 5. Corrigir identificadores gerais
        content = content.replace('CloifHandle', 'CloHandle')
        content = content.replace('memift', 'memcpy')
        content = content.replace('errorrs.h', 'errors.h')
        content = content.replace('log_errorr', 'log_error')
        content = content.replace('falif', 'false')
        content = content.replace('falfe', 'false')
        content = content.replace('fizeof', 'sizeof')
        content = content.replace('mullptr', 'nullptr')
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
        
        # 6. Corrigir includes em linhas específicas
        lines = content.split('\n')
        new_lines = []
        for line in lines:
            # Preservar diretivas #include
            if line.strip().startswith('#include'):
                # Corrigir apenas erros óbvios em includes
                line = line.replace('<unordered_ift>', '<unordered_map>')
                line = line.replace('<system_errorr>', '<system_error>')
            new_lines.append(line)
        content = '\n'.join(new_lines)
        
        # Contar mudanças
        if content != original:
            fixes_count = len(original) - len(content)
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            return fixes_count
        return 0
        
    except Exception as e:
        print(f"    [ERROR] {filepath}: {e}")
        return -1

def main():
    print("=" * 70)
    print("REVISÃO MANUAL DE TRADUÇÕES C++")
    print("=" * 70)
    
    # Lista de arquivos para corrigir (prioridade nos mais críticos)
    files = list(ROOT.glob("src/inference_pio/plugins/common/*.cpp")) + \
            list(ROOT.glob("src/inference_pio/plugins/common/*.h")) + \
            list(ROOT.glob("src/inference_pio/plugins/cpu/native_src/*.cpp")) + \
            list(ROOT.glob("src/inference_pio/plugins/cpu/native_src/*.h"))
    
    total_files = len(files)
    fixed_files = 0
    total_fixes = 0
    
    print(f"\nProcessando {total_files} arquivos...\n")
    
    for i, filepath in enumerate(sorted(files), 1):
        result = fix_file(filepath)
        if result > 0:
            fixed_files += 1
            total_fixes += result
            print(f"   [{i}/{total_files}] {filepath.name}: {result} correções")
        elif result == 0:
            print(f"   [{i}/{total_files}] {filepath.name}: OK (sem mudanças)")
    
    print(f"\n{'=' * 70}")
    print(f"RESUMO: {fixed_files}/{total_files} arquivos corrigidos")
    print(f"        {total_fixes} correções aplicadas")
    print(f"{'=' * 70}")

if __name__ == "__main__":
    main()
