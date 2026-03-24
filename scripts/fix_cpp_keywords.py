#!/usr/bin/env python3
"""Script para reverter traduções incorretas de palavras-chave C++"""

import os
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent

def fix_cpp_keywords():
    """Reverter traduções incorretas de palavras-chave C++"""
    print("=" * 70)
    print("REVERTENDO TRADUÇÕES DE PALAVRAS-CHAVE C++")
    print("=" * 70)
    
    # Traduções incorretas para reverter
    fixes = {
        # Palavras-chave C++
        'constante': 'const',
        'tempo': 'time',
        'tamanho': 'size',
        'arquivo': 'file',
        'linha': 'line',
        'mensagem': 'message',
        'nível': 'level',
        'padrão': 'default',
        'caso': 'case',
        'interromper': 'break',
        'retornar': 'return',
        'se': 'if',
        'senão': 'else',
        'enquanto': 'while',
        'para': 'for',
        'fazer': 'do',
        'mudar': 'switch',
        'continuar': 'continue',
        'classe': 'class',
        'estrutura': 'struct',
        'união': 'union',
        'enumeração': 'enum',
        'modelo': 'template',
        'typename': 'typename',
        'typedef': 'typedef',
        'usando': 'using',
        'namespace': 'namespace',
        'público': 'public',
        'privado': 'private',
        'protegido': 'protected',
        'virtual': 'virtual',
        'explícito': 'explicit',
        'amigo': 'friend',
        'inline': 'inline',
        'estático': 'static',
        'externo': 'extern',
        'registro': 'register',
        'volátil': 'volatile',
        'const_cast': 'const_cast',
        'dynamic_cast': 'dynamic_cast',
        'reinterpret_cast': 'reinterpret_cast',
        'static_cast': 'static_cast',
        
        # Tipos
        'inteiro': 'int',
        'curto': 'short',
        'longo': 'long',
        'assinado': 'signed',
        'não assinado': 'unsigned',
        'flutuante': 'float',
        'duplo': 'double',
        'booleano': 'bool',
        'caractere': 'char',
        'vazio': 'void',
        'verdadeiro': 'true',
        'falso': 'false',
        'nulo': 'null',
        'nullptr': 'nullptr',
        
        # Includes
        '<ctime>': '<ctime>',
        '<cstring>': '<cstring>',
        '<cstdio>': '<cstdio>',
        '<cstdlib>': '<cstdlib>',
        '<iostream>': '<iostream>',
        '<vector>': '<vector>',
        '<string>': '<string>',
        '<map>': '<map>',
        '<unordered_map>': '<unordered_map>',
        '<set>': '<set>',
        '<algorithm>': '<algorithm>',
        '<memory>': '<memory>',
        '<functional>': '<functional>',
        '<stdexcept>': '<stdexcept>',
        '<cassert>': '<cassert>',
        '<cerrno>': '<cerrno>',
        '<clocale>': '<clocale>',
        '<cmath>': '<cmath>',
        '<cstddef>': '<cstddef>',
        '<cstdint>': '<cstdint>',
        
        # Funções C
        'printf': 'printf',
        'fprintf': 'fprintf',
        'sprintf': 'sprintf',
        'snprintf': 'snprintf',
        'malloc': 'malloc',
        'free': 'free',
        'realloc': 'realloc',
        'calloc': 'calloc',
        'memcpy': 'memcpy',
        'memset': 'memset',
        'memmove': 'memmove',
        'strlen': 'strlen',
        'strcpy': 'strcpy',
        'strncpy': 'strncpy',
        'strcmp': 'strcmp',
        'strcat': 'strcat',
        'fopen': 'fopen',
        'fclose': 'fclose',
        'fread': 'fread',
        'fwrite': 'fwrite',
        'fflush': 'fflush',
        'stderr': 'stderr',
        'stdout': 'stdout',
        'stdin': 'stdin',
        'EOF': 'EOF',
        'NULL': 'NULL',
        'size_t': 'size_t',
        'FILE': 'FILE',
        
        # Macros e identificadores específicos
        'log_errorr': 'log_error',
        'log_warn': 'log_warn',
        'log_info': 'log_info',
        'log_warning': 'log_warning',
        'ErrorrCode': 'ErrorCode',
        'errorr': 'error',
        'advertência': 'warning',
        'informação': 'info',
        'depuração': 'debug',
        'fatal': 'fatal',
        'sucesso': 'success',
        'erro': 'error',
        'CPU_ERROR_INVALID_ARG': 'CPU_ERROR_INVALID_ARG',
        'CPU_ERROR_MEMORY': 'CPU_ERROR_MEMORY',
        'CHECK_CPU_VOID': 'CHECK_CPU_VOID',
        'CHECK_CPU_ALLOC': 'CHECK_CPU_ALLOC',
        'CHECK_CPU': 'CHECK_CPU',
        'DEVICE_TYPE_CPU': 'DEVICE_TYPE_CPU',
        'DEVICE_TYPE_GPU': 'DEVICE_TYPE_GPU',
        'DEVICE_TYPE_OPENCL': 'DEVICE_TYPE_OPENCL',
        'device_info': 'device_info',
        'GPUDevice': 'GPUDevice',
        'device': 'device',
        'type': 'type',
        'inference_pio': 'inference_pio',
    }
    
    # Arquivos para corrigir
    files_to_fix = [
        ROOT / "src" / "inference_pio" / "plugins" / "common" / "errors.h",
        ROOT / "src" / "inference_pio" / "plugins" / "common" / "multi_gpu_loader.cpp",
        ROOT / "src" / "inference_pio" / "plugins" / "common" / "pipeline_heterogeneous.cpp",
        ROOT / "src" / "inference_pio" / "plugins" / "cpu" / "native_src" / "flash_attention_unified.cpp",
        ROOT / "src" / "inference_pio" / "plugins" / "cpu" / "native_src" / "fallback" / "flash_attention_cpu.cpp",
        ROOT / "src" / "inference_pio" / "plugins" / "common" / "raii_utils.h",
    ]
    
    # Adicionar todos os .cpp e .h da pasta common
    common_dir = ROOT / "src" / "inference_pio" / "plugins" / "common"
    for f in common_dir.glob("*.cpp"):
        if f not in files_to_fix:
            files_to_fix.append(f)
    for f in common_dir.glob("*.h"):
        if f not in files_to_fix:
            files_to_fix.append(f)
    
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
            
            # Aplicar correções (ordem importa - mais específicos primeiro)
            for wrong, correct in sorted(fixes.items(), key=lambda x: -len(x[0])):
                if wrong in content:
                    count = content.count(wrong)
                    content = content.replace(wrong, correct)
                    file_changes += count
            
            if file_changes > 0:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                
                files_changed += 1
                total_changes += file_changes
                
                if files_changed <= 20:
                    print(f"   -> {file_path.relative_to(ROOT)}: {file_changes} correções")
                    
        except Exception as e:
            print(f"    [ERROR] {file_path}: {e}")
    
    print(f"\n   [OK] {total_changes} correções em {files_changed} arquivos")

if __name__ == "__main__":
    fix_cpp_keywords()
