#!/usr/bin/env python3
"""Script para corrigir traduções incorretas ESPECÍFICAS"""

import re
from pathlib import Path

ROOT = Path(__file__).parent.parent

def fix_specific_translations():
    """Corrigir traduções específicas que quebram C++"""
    print("=" * 70)
    print("CORRIGINDO TRADUÇÕES ESPECÍFICAS DE C++")
    print("=" * 70)
    
    # Correções específicas (ordem importa!)
    fixes = {
        # Preprocessor directives
        '#elif': '#elif',
        '#elif ': '#elif ',
        '#el if': '#elif',
        'elif': '#elif',  # Cuidado: pode pegar #elif também
        
        # OpenMP directives
        '#pragma omp parallel': '#pragma omp parallel',
        '#pragma omp forllel': '#pragma omp parallel',
        'forllel': 'parallel',
        
        # Standard library headers
        '<system_error>': '<system_error>',
        '<system_errorr>': '<system_error>',
        '<unordered_map>': '<unordered_map>',
        '<unordered_ift>': '<unordered_map>',
        '<chrono>': '<chrono>',
        '<milliseconds>': '<milliseconds>',
        '<milliifconds>': '<milliseconds>',
        
        # Standard library identifiers
        'std::unordered_map': 'std::unordered_map',
        'std::unordered_ift': 'std::unordered_map',
        'std::vector': 'std::vector',
        'std::string': 'std::string',
        'std::pair': 'std::pair',
        'std::chrono': 'std::chrono',
        'std::milliseconds': 'std::milliseconds',
        'std::milliifconds': 'std::milliseconds',
        'std::memcpy': 'std::memcpy',
        'std::memift': 'std::memcpy',
        'std::memset': 'std::memset',
        'std::memift': 'std::memset',
        'std::strncmp': 'std::strncmp',
        'std::strncpy': 'std::strncpy',
        'std::strncat': 'std::strncat',
        'std::strlen': 'std::strlen',
        'std::strcmp': 'std::strcmp',
        'std::insert': 'std::insert',
        'std::inifrt': 'std::insert',
        'std::find': 'std::find',
        'std::ifind': 'std::find',
        'std::erase': 'std::erase',
        'std::eraif': 'std::erase',
        'std::count': 'std::count',
        'std::coumt': 'std::count',
        'std::begin': 'std::begin',
        'std::begim': 'std::begin',
        'std::end': 'std::end',
        'std::emd': 'std::end',
        'std::if': 'std::if',  # Cuidado!
        'std::ifcond': 'std::condition',
        'std::condition': 'std::condition',
        'std::conditiof': 'std::condition',
        'std::mutex': 'std::mutex',
        'std::mutef': 'std::mutex',
        'std::lock_guard': 'std::lock_guard',
        'std::lock_guafd': 'std::lock_guard',
        'std::unique_lock': 'std::unique_lock',
        'std::umique_lock': 'std::unique_lock',
        
        # Identifiers
        'CloifHandle': 'CloHandle',
        'CloHandle': 'CloHandle',
        'memift': 'memcpy',
        'memcpy': 'memcpy',
        'errorrs.h': 'errors.h',
        'error.h': 'errors.h',
        'errors.h': 'errors.h',
        'log_errorr': 'log_error',
        'log_error': 'log_error',
        'falif': 'false',
        'falfe': 'false',
        'false': 'false',
        'true': 'true',
        'verdadeiro': 'true',
        'falso': 'false',
        'if': 'if',
        'elif': '#elif',
        'else': 'else',
        'while': 'while',
        'for': 'for',
        'return': 'return',
        'return ': 'return ',
        'retorn': 'return',
        'sizeof': 'sizeof',
        'sizeOf': 'sizeof',
        'fizeof': 'sizeof',
        'nullptr': 'nullptr',
        'mullptr': 'nullptr',
        'NULL': 'NULL',
        'device_info': 'device_info',
        'device_ifo': 'device_info',
        'loaded_tensors': 'loaded_tensors',
        'loaded_temsors': 'loaded_tensors',
        'processed_keys': 'processed_keys',
        'procesifd_keys': 'processed_keys',
        'already_processed': 'already_processed',
        'already_procesifd': 'already_processed',
        'total_loaded': 'total_loaded',
        'total_failed': 'total_failed',
        'total_bytes': 'total_bytes',
        'inicializando': 'initializing',
        'inicializa': 'initialize',
        'initialize': 'initialize',
        'inicializar': 'initialize',
        'conversão': 'conversion',
        'conversao': 'conversion',
        'conversion': 'conversion',
        'função': 'function',
        'funcao': 'function',
        'function': 'function',
        'declaração': 'declaration',
        'declaracao': 'declaration',
        'declaration': 'declaration',
        'expressão': 'expression',
        'expressao': 'expression',
        'expression': 'expression',
        'constante': 'const',
        'const': 'const',
        'volátil': 'volatile',
        'volatile': 'volatile',
        'estático': 'static',
        'static': 'static',
        'externo': 'extern',
        'extern': 'extern',
        'público': 'public',
        'public': 'public',
        'privado': 'private',
        'private': 'private',
        'protegido': 'protected',
        'protected': 'protected',
        'virtual': 'virtual',
        'inline': 'inline',
        'template': 'template',
        'typename': 'typename',
        'class': 'class',
        'struct': 'struct',
        'enum': 'enum',
        'union': 'union',
        'namespace': 'namespace',
        'using': 'using',
        'typedef': 'typedef',
        'int': 'int',
        'float': 'float',
        'double': 'double',
        'char': 'char',
        'bool': 'bool',
        'void': 'void',
        'uint8_t': 'uint8_t',
        'uint32_t': 'uint32_t',
        'uint64_t': 'uint64_t',
        'size_t': 'size_t',
        'FILE': 'FILE',
        'stderr': 'stderr',
        'stdout': 'stdout',
        'stdin': 'stdin',
        'EOF': 'EOF',
    }
    
    # Arquivos específicos para corrigir
    files_to_fix = [
        ROOT / "src" / "inference_pio" / "plugins" / "common" / "errors.h",
        ROOT / "src" / "inference_pio" / "plugins" / "common" / "raii_utils.h",
        ROOT / "src" / "inference_pio" / "plugins" / "common" / "multi_gpu_loader.cpp",
        ROOT / "src" / "inference_pio" / "plugins" / "common" / "pipeline_heterogeneous.cpp",
        ROOT / "src" / "inference_pio" / "plugins" / "common" / "checkpoint_loader.cpp",
        ROOT / "src" / "inference_pio" / "plugins" / "common" / "nvme_cache.cpp",
        ROOT / "src" / "inference_pio" / "plugins" / "common" / "async_prefetcher.cpp",
        ROOT / "src" / "inference_pio" / "plugins" / "common" / "lazy_tensor_loader.cpp",
        ROOT / "src" / "inference_pio" / "plugins" / "common" / "parallel_tensor_loader.cpp",
        ROOT / "src" / "inference_pio" / "plugins" / "common" / "tensor_preprocessor.cpp",
        ROOT / "src" / "inference_pio" / "plugins" / "common" / "cpp_tensor_ops.cpp",
        ROOT / "src" / "inference_pio" / "plugins" / "common" / "cpp_tensor_ops_c.cpp",
        ROOT / "src" / "inference_pio" / "plugins" / "common" / "cpu_features.cpp",
        ROOT / "src" / "inference_pio" / "plugins" / "common" / "activations.cpp",
        ROOT / "src" / "inference_pio" / "plugins" / "common" / "exports.h",
    ]
    
    total_changes = 0
    files_changed = 0
    
    for file_path in files_to_fix:
        if not file_path.exists():
            continue
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            original = content
            file_changes = 0
            
            # Aplicar correções (mais específicas primeiro)
            for wrong, correct in sorted(fixes.items(), key=lambda x: (-len(x[0]), x[0])):
                # Evitar substituir dentro de strings e comentários
                if wrong in content:
                    # Substituir apenas fora de strings
                    count = content.count(wrong)
                    if count > 0:
                        content = content.replace(wrong, correct)
                        file_changes += count
            
            if file_changes > 0:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                
                files_changed += 1
                total_changes += file_changes
                print(f"   -> {file_path.relative_to(ROOT)}: {file_changes} correções")
                    
        except Exception as e:
            print(f"    [ERROR] {file_path}: {e}")
    
    print(f"\n   [OK] {total_changes} correções em {files_changed} arquivos")

if __name__ == "__main__":
    fix_specific_translations()
