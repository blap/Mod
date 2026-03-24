#!/usr/bin/env python3
"""Script de Correção de Imports Falhantes"""

import os
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent

def fix_errors_import():
    """Corrigir import de errors.h"""
    print("\n" + "=" * 60)
    print("CORRIGINDO IMPORT: errors")
    print("=" * 60)
    
    # Criar errors.py wrapper Python se não existir
    errors_py = ROOT / "src" / "inference_pio" / "plugins" / "common" / "errors.py"
    
    if not errors_py.exists():
        content = '''"""
Errors module - Python wrapper for C++ errors.h

Provides error codes and logging functions.
"""

# Error codes (matching C++ errors.h)
class ErrorCode:
    SUCCESS = 0
    ERROR_INVALID_ARG = -1
    ERROR_MEMORY = -2
    ERROR_FILE_NOT_FOUND = -3
    ERROR_FILE_READ = -4
    ERROR_FILE_WRITE = -5
    ERROR_CUDA = -6
    ERROR_OPENCL = -7
    ERROR_CPU_FEATURE = -8
    ERROR_UNKNOWN = -99

# Log levels
class LogLevel:
    DEBUG = 0
    INFO = 1
    WARNING = 2
    ERROR = 3
    FATAL = 4

def get_error_name(code):
    """Get error name from code."""
    names = {
        0: "SUCCESS",
        -1: "ERROR_INVALID_ARG",
        -2: "ERROR_MEMORY",
        -3: "ERROR_FILE_NOT_FOUND",
        -4: "ERROR_FILE_READ",
        -5: "ERROR_FILE_WRITE",
        -6: "ERROR_CUDA",
        -7: "ERROR_OPENCL",
        -8: "ERROR_CPU_FEATURE",
        -99: "ERROR_UNKNOWN",
    }
    return names.get(code, "UNKNOWN")

def log_error(message, file=None, line=None):
    """Log error message."""
    import sys
    from datetime import datetime
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    location = f"{file}:{line}" if file and line else ""
    msg = f"{timestamp} [ERROR] {location}: {message}" if location else f"{timestamp} [ERROR]: {message}"
    print(msg, file=sys.stderr)

def log_warning(message, file=None, line=None):
    """Log warning message."""
    import sys
    from datetime import datetime
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    location = f"{file}:{line}" if file and line else ""
    msg = f"{timestamp} [WARNING] {location}: {message}" if location else f"{timestamp} [WARNING]: {message}"
    print(msg)

def log_info(message, file=None, line=None):
    """Log info message."""
    from datetime import datetime
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    location = f"{file}:{line}" if file and line else ""
    msg = f"{timestamp} [INFO] {location}: {message}" if location else f"{timestamp} [INFO]: {message}"
    print(msg)
'''
        
        with open(errors_py, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"   [OK] errors.py criado")
    else:
        print(f"   [OK] errors.py já existe")

def fix_opencl_imports():
    """Corrigir imports OpenCL que falharam"""
    print("\n" + "=" * 60)
    print("CORRIGINDO IMPORTS: OpenCL")
    print("=" * 60)
    
    # Verificar cl_structs.py
    cl_structs = ROOT / "src" / "inference_pio" / "plugins" / "opencl" / "cl_structs.py"
    
    if cl_structs.exists():
        with open(cl_structs, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Adicionar aliases para compatibilidade
        if 'cl_platform_id' not in content:
            # Adicionar no final
            aliases = '''

# Aliases para compatibilidade (nomes originais em lowercase)
# Usar as classes PascalCase: ClPlatformId, ClDeviceId, etc.
cl_platform_id = ClPlatformId
cl_device_id = ClDeviceId
cl_context = ClContext
cl_command_queue = ClCommandQueue
cl_program = ClProgram
cl_kernel = ClKernel
cl_mem = ClMem
cl_event = ClEvent
'''
            content += aliases
            
            with open(cl_structs, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"   [OK] Aliases OpenCL adicionados")
        else:
            print(f"   [OK] Aliases OpenCL já existem")
    
    # Corrigir imports em opencl_backend.py e opencl_kernels.py
    for module_name in ['opencl_backend', 'opencl_kernels']:
        module_file = ROOT / "src" / "inference_pio" / "plugins" / "opencl" / f"{module_name}.py"
        
        if module_file.exists():
            with open(module_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Substituir imports lowercase por PascalCase
            replacements = [
                ('from .cl_structs import cl_platform_id', 'from .cl_structs import ClPlatformId as cl_platform_id'),
                ('from .cl_structs import cl_device_id', 'from .cl_structs import ClDeviceId as cl_device_id'),
                ('from .cl_structs import cl_context', 'from .cl_structs import ClContext as cl_context'),
                ('from .cl_structs import cl_command_queue', 'from .cl_structs import ClCommandQueue as cl_command_queue'),
                ('from .cl_structs import cl_program', 'from .cl_structs import ClProgram as cl_program'),
                ('from .cl_structs import cl_kernel', 'from .cl_structs import ClKernel as cl_kernel'),
                ('from .cl_structs import cl_mem', 'from .cl_structs import ClMem as cl_mem'),
                ('from .cl_structs import cl_event', 'from .cl_structs import ClEvent as cl_event'),
            ]
            
            changes = 0
            for old, new in replacements:
                if old in content:
                    content = content.replace(old, new)
                    changes += 1
            
            if changes > 0:
                with open(module_file, 'w', encoding='utf-8') as f:
                    f.write(content)
                print(f"   [OK] {module_name}.py: {changes} imports corrigidos")
            else:
                print(f"   [OK] {module_name}.py: imports OK")

def fix_conv2d_import_error():
    """Corrigir ImportErrorr em conv2d_wrapper.py"""
    print("\n" + "=" * 60)
    print("CORRIGINDO: conv2d_wrapper.py")
    print("=" * 60)
    
    conv2d_wrapper = ROOT / "src" / "inference_pio" / "plugins" / "cpu" / "native_src" / "conv2d_wrapper.py"
    
    if conv2d_wrapper.exists():
        with open(conv2d_wrapper, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Corrigir typo ImportErrorr
        if 'ImportErrorr' in content:
            content = content.replace('ImportErrorr', 'ImportError')
            
            with open(conv2d_wrapper, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"   [OK] ImportErrorr corrigido")
        else:
            print(f"   [OK] Sem typos em conv2d_wrapper.py")

def fix_backend_init():
    """Corrigir backend/__init__.py"""
    print("\n" + "=" * 60)
    print("CORRIGINDO: backend/__init__.py")
    print("=" * 60)
    
    backend_init = ROOT / "src" / "inference_pio" / "core" / "engine" / "__init__.py"
    
    if backend_init.exists():
        with open(backend_init, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Corrigir typo ImportErrorr
        if 'ImportErrorr' in content:
            content = content.replace('ImportErrorr', 'ImportError')
            
            with open(backend_init, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"   [OK] ImportErrorr corrigido")
        else:
            print(f"   [OK] Sem typos em backend/__init__.py")

def main():
    print("=" * 60)
    print("CORREÇÃO DE IMPORTS FALHANTES")
    print("=" * 60)
    
    # 1. Criar errors.py
    fix_errors_import()
    
    # 2. Corrigir imports OpenCL
    fix_opencl_imports()
    
    # 3. Corrigir conv2d_wrapper.py
    fix_conv2d_import_error()
    
    # 4. Corrigir backend/__init__.py
    fix_backend_init()
    
    print("\n" + "=" * 60)
    print("[OK] IMPORTS FALHANTES CORRIGIDOS")
    print("=" * 60)

if __name__ == "__main__":
    main()
