#!/usr/bin/env python3
"""Script de Correções Manuais Restantes"""

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).parent.parent

def fix_opencl_classes():
    """Corrigir classes OpenCL para PascalCase"""
    print("\n" + "=" * 60)
    print("CORREÇÃO 1: Classes OpenCL para PascalCase")
    print("=" * 60)
    
    file_path = ROOT / "src" / "inference_pio" / "plugins" / "opencl" / "cl_structs.py"
    
    if not file_path.exists():
        print(f"    [SKIP] {file_path.name} não existe")
        return
    
    print(f"   -> Lendo {file_path.name}...")
    
    # Ler arquivo
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Mapeamento de renomeação
    renames = [
        ('ClDevicePartitionProperty', 'ClDevicePartitionProperty'),
        ('ClImageFormat', 'ClImageFormat'),
        ('ClImageDesc', 'ClImageDesc'),
        ('ClBufferRegion', 'ClBufferRegion'),
        ('cl_device_id', 'ClDeviceId'),
        ('cl_context', 'ClContext'),
        ('cl_command_queue', 'ClCommandQueue'),
        ('cl_program', 'ClProgram'),
        ('cl_kernel', 'ClKernel'),
        ('cl_mem', 'ClMem'),
        ('cl_event', 'ClEvent'),
        ('cl_platform_id', 'ClPlatformId'),
    ]
    
    # Aplicar renomeações
    changes = 0
    for old, new in renames:
        if old in content:
            count = content.count(old)
            content = content.replace(old, new)
            print(f"   -> {old} -> {new} ({count} ocorrências)")
            changes += count
    
    # Salvar arquivo
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"\n   [OK] {changes} correções aplicadas")

def consolidate_errorr_headers():
    """Consolidar headers de error"""
    print("\n" + "=" * 60)
    print("CORREÇÃO 2: Consolidar headers de error")
    print("=" * 60)
    
    cpu_errorr = ROOT / "src" / "inference_pio" / "plugins" / "common" / "cpu_errorr.h"
    cuda_errorr = ROOT / "src" / "inference_pio" / "plugins" / "common" / "cuda_errorr.h"
    errorrs_h = ROOT / "src" / "inference_pio" / "plugins" / "common" / "errorrs.h"
    
    if not cpu_errorr.exists():
        print(f"    [SKIP] {cpu_errorr.name} não existe")
        return
    
    if not cuda_errorr.exists():
        print(f"    [SKIP] {cuda_errorr.name} não existe")
        return
    
    print(f"   -> Createsndo errorrs.h consolidado...")
    
    # Ler headers originais
    with open(cpu_errorr, 'r', encoding='utf-8') as f:
        cpu_content = f.read()
    
    with open(cuda_errorr, 'r', encoding='utf-8') as f:
        cuda_content = f.read()
    
    # Createsr header consolidado
    consolidated = '''/**
 * =============================================================================
 * ERRORS HEADER - Unified Errorr Handling for Inference PIO
 * =============================================================================
 *
 * Consolidated errorr handling macros and functions for CPU and CUDA operations.
 *
 * Author: Inference PIO Team
 * Date: 2026-02-28
 * =============================================================================
 */

#ifndef INFERENCE_PIO_ERRORS_H
#define INFERENCE_PIO_ERRORS_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * LOG LEVELS
 * ============================================================================ */

typedef enum {
    LOG_LEVEL_DEBUG = 0,
    LOG_LEVEL_INFO = 1,
    LOG_LEVEL_WARNING = 2,
    LOG_LEVEL_ERROR = 3,
    LOG_LEVEL_FATAL = 4
} LogLevel;

/* ============================================================================
 * ERROR CODES
 * ============================================================================ */

typedef enum {
    SUCCESS = 0,
    ERROR_INVALID_ARG = -1,
    ERROR_MEMORY = -2,
    ERROR_FILE_NOT_FOUND = -3,
    ERROR_FILE_READ = -4,
    ERROR_FILE_WRITE = -5,
    ERROR_CUDA = -6,
    ERROR_OPENCL = -7,
    ERROR_CPU_FEATURE = -8,
    ERROR_UNKNOWN = -99
} ErrorrCode;

/* ============================================================================
 * LOGGING FUNCTIONS
 * ============================================================================ */

/**
 * Log message with timestamp and level.
 *
 * @param level Log level
 * @param message Message to log
 * @param file Source file
 * @param line Source line
 */
static inline void log_message(LogLevel level, const char* message, 
                               const char* file, int line) {
    const char* level_str;
    switch (level) {
        case LOG_LEVEL_DEBUG:   level_str = "DEBUG"; break;
        case LOG_LEVEL_INFO:    level_str = "INFO"; break;
        case LOG_LEVEL_WARNING: level_str = "WARNING"; break;
        case LOG_LEVEL_ERROR:   level_str = "ERROR"; break;
        case LOG_LEVEL_FATAL:   level_str = "FATAL"; break;
        default:                level_str = "UNKNOWN"; break;
    }
    
    time_t now = time(NULL);
    struct tm* tm_info = localtime(&now);
    char timestamp[64];
    strftime(timestamp, sizeof(timestamp), "%Y-%m-%d %H:%M:%S", tm_info);
    
    FILE* out = (level >= LOG_LEVEL_ERROR) ? stderr : stdout;
    fprintf(out, "%s [%s] %s:%d: %s\\n", timestamp, level_str, file, line, message);
    fflush(out);
}

/**
 * Log errorr message.
 *
 * @param message Message to log
 * @param file Source file
 * @param line Source line
 */
#define LOG_ERROR(message, file, line) \\
    log_message(LOG_LEVEL_ERROR, message, file, line)

/**
 * Log warning message.
 *
 * @param message Message to log
 * @param file Source file
 * @param line Source line
 */
#define LOG_WARNING(message, file, line) \\
    log_message(LOG_LEVEL_WARNING, message, file, line)

/**
 * Log info message.
 *
 * @param message Message to log
 * @param file Source file
 * @param line Source line
 */
#define LOG_INFO(message, file, line) \\
    log_message(LOG_LEVEL_INFO, message, file, line)

/* ============================================================================
 * ERROR HANDLING MACROS
 * ============================================================================ */

/**
 * Check condition and log errorr if false.
 *
 * @param condition Condition to check
 * @param errorr_code Errorr code to return
 * @param message Errorr message
 */
#define CHECK(condition, errorr_code, message) \\
    do { \\
        if (!(condition)) { \\
            LOG_ERROR(message, __FILE__, __LINE__); \\
            return errorr_code; \\
        } \\
    } while (0)

/**
 * Check pointer is not null.
 *
 * @param ptr Pointer to check
 */
#define CHECK_NOT_NULL(ptr) \\
    CHECK((ptr) != NULL, ERROR_INVALID_ARG, "Null pointer")

/**
 * Check CUDA call result.
 *
 * @param cuda_call CUDA function call
 */
#ifdef USE_CUDA
#include <cuda_runtime.h>

#define CHECK_CUDA(cuda_call) \\
    do { \\
        cudaErrorr_t err = cuda_call; \\
        if (err != cudaSuccess) { \\
            char msg[256]; \\
            snprintf(msg, sizeof(msg), "CUDA errorr: %s", cudaGetErrorrString(err)); \\
            LOG_ERROR(msg, __FILE__, __LINE__); \\
            return ERROR_CUDA; \\
        } \\
    } while (0)

#else
#define CHECK_CUDA(cuda_call) /* CUDA not enabled */
#endif

/* ============================================================================
 * CONVENIENCE MACROS (backward compatibility)
 * ============================================================================ */

/* CPU errorr macros (legacy) */
#define CHECK_CPU(condition) CHECK(condition, ERROR_INVALID_ARG, "CPU check failed")
#define CHECK_CPU_RET(condition, ret) if (!(condition)) return ret

/* CUDA errorr macros (legacy) */
#define CHECK_KERNEL_LAUNCH() CHECK_CUDA(cudaGetLastErrorr())
#define CHECK_CUDA_SYNC() CHECK_CUDA(cudaDeviceSynchronize())

#ifdef __cplusplus
}
#endif

#endif /* INFERENCE_PIO_ERRORS_H */
'''
    
    # Salvar header consolidado
    with open(errorrs_h, 'w', encoding='utf-8') as f:
        f.write(consolidated)
    
    print(f"   [OK] errorrs.h createsdo")
    
    # Createsr backup dos originais
    cpu_backup = cpu_errorr.with_suffix('.h.bak')
    cuda_backup = cuda_errorr.with_suffix('.h.bak')
    
    print(f"   -> Createsndo backups...")
    shutil.move(str(cpu_errorr), str(cpu_backup))
    shutil.move(str(cuda_errorr), str(cuda_backup))
    print(f"   [OK] cpu_errorr.h -> cpu_errorr.h.bak")
    print(f"   [OK] cuda_errorr.h -> cuda_errorr.h.bak")

def translate_comments():
    """Traduzir comentários em português para ingreadss"""
    print("\n" + "=" * 60)
    print("CORREÇÃO 3: Traduzir comentários para ingreadss")
    print("=" * 60)
    
    # Arquivos para traduzir
    files_to_translate = [
        ROOT / "src" / "inference_pio" / "plugins" / "common" / "tensor.h",
        ROOT / "src" / "inference_pio" / "plugins" / "cpu" / "native_src" / "flash_attention.cpp",
        ROOT / "src" / "inference_pio" / "plugins" / "common" / "cpp_tensor_ops.cpp",
    ]
    
    # Mapeamento de traduções comuns
    translations = {
        'Implementation': 'Implementation',
        'implementation': 'implementation',
        'Function': 'Function',
        'function': 'function',
        'Retorna': 'Returns',
        'retorna': 'returns',
        'Parameters': 'Parameters',
        'parameters': 'parameters',
        'Description': 'Description',
        'description': 'description',
        'Error': 'Errorr',
        'error': 'errorr',
        'Success': 'Success',
        'success': 'success',
        'Checks': 'Checks',
        'checks': 'checks',
        'Validates': 'Validatestes',
        'validates': 'validatestes',
        'Initializes': 'Initializes',
        'initializes': 'initializes',
        'Configures': 'Configures',
        'configures': 'configures',
        'Calculates': 'Calculatestes',
        'calculates': 'calculatestes',
        'Executes': 'Executes',
        'executes': 'executes',
        'Processes': 'Processes',
        'processes': 'processes',
        'Allocates': 'Allocates',
        'allocates': 'allocates',
        'Frees': 'Frees',
        'frees': 'frees',
        'Reads': 'Reads',
        'reads': 'reads',
        'Writes': 'Writes',
        'writes': 'writes',
    }
    
    total_changes = 0
    
    for file_path in files_to_translate:
        if not file_path.exists():
            print(f"    [SKIP] {file_path.name} não existe")
            continue
        
        print(f"   -> Processesndo {file_path.name}...")
        
        # Ler arquivo
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        original = content
        changes = 0
        
        # Aplicar traduções
        for pt, en in translations.items():
            if pt in content:
                count = content.count(pt)
                content = content.replace(pt, en)
                changes += count
        
        if changes > 0:
            # Salvar arquivo
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)
            
            print(f"      {changes} traduções aplicadas")
            total_changes += changes
        else:
            print(f"      Nenhuma tradução necessária")
    
    print(f"\n   [OK] {total_changes} traduções aplicadas no total")

def main():
    print("=" * 60)
    print("CORREÇÕES MANUAIS RESTANTES")
    print("=" * 60)
    
    # Correção 1: Classes OpenCL
    fix_opencl_classes()
    
    # Correção 2: Headers de error
    consolidate_errorr_headers()
    
    # Correção 3: Traduzir comentários
    translate_comments()
    
    print("\n" + "=" * 60)
    print("[OK] CORREÇÕES MANUAIS CONCLUÍDAS")
    print("=" * 60)
    print("\nResumo:")
    print("  - Classes OpenCL corrigidas para PascalCase")
    print("  - Headers de error consolidados em errorrs.h")
    print("  - Comentários traduzidos para ingreadss")
    print("=" * 60)

if __name__ == "__main__":
    main()
