@echo off
REM =============================================================================
REM BUILD SCRIPT - TESTES CUDA NATIVOS FLASH ATTENTION
REM =============================================================================
REM
REM Compila os testes CUDA nativos para Flash Attention V1/V2/V3/V4.
REM
REM Requisitos:
REM - CUDA Toolkit 12.9+
REM - NVCC compiler
REM - DLLs do Flash Attention compiladas em build/
REM
REM Usage:
REM   build_cuda_tests.bat [debug|release]
REM
REM Autor: Inference PIO Team
REM Data: 2026-03-17
REM =============================================================================

setlocal enabledelayedexpansion

REM Configurações
set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9
set NVCC=nvcc
set BUILD_DIR=build
set TEST_DIR=tests\test_flash_attention_all_versions
set OUTPUT_EXE=%BUILD_DIR%\test_flash_attention_cuda.exe

REM Arquitetura alvo (sm_61 para Pascal)
set ARCH=sm_61

REM Verificar argumentos
set BUILD_TYPE=release
if "%1"=="debug" set BUILD_TYPE=debug
if "%1"=="Debug" set BUILD_TYPE=debug

echo =============================================================================
echo BUILD - TESTES CUDA NATIVOS FLASH ATTENTION
echo =============================================================================
echo.
echo Build Type: %BUILD_TYPE%
echo Architecture: %ARCH%
echo Output: %OUTPUT_EXE%
echo.

REM Verificar CUDA
where %NVCC% >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERRO] NVCC nao encontrado. Verifique instalacao do CUDA Toolkit.
    exit /b 1
)

echo [INFO] NVCC encontrado: %NVCC%
echo.

REM Criar diretorio de build
if not exist %BUILD_DIR% mkdir %BUILD_DIR%

REM Verificar DLLs
echo Verificando DLLs do Flash Attention...
set DLLS_FOUND=0

if exist build\flash_attention_pascal.dll (
    echo   [OK] V1: flash_attention_pascal.dll
    set /a DLLS_FOUND+=1
) else (
    echo   [WARN] V1: flash_attention_pascal.dll nao encontrada
)

if exist build\flash_attention_pascal_optimized.dll (
    echo   [OK] V2: flash_attention_pascal_optimized.dll
    set /a DLLS_FOUND+=1
) else (
    echo   [WARN] V2: flash_attention_pascal_optimized.dll nao encontrada
)

if exist build\flash_attention_pascal_v3.dll (
    echo   [OK] V3: flash_attention_pascal_v3.dll
    set /a DLLS_FOUND+=1
) else (
    echo   [WARN] V3: flash_attention_pascal_v3.dll nao encontrada
)

if exist build\flash_attention_pascal_optimized_v4.dll (
    echo   [OK] V4: flash_attention_pascal_optimized_v4.dll
    set /a DLLS_FOUND+=1
) else (
    echo   [WARN] V4: flash_attention_pascal_optimized_v4.dll nao encontrada
)

echo.
echo DLLs encontradas: %DLLS_FOUND%
echo.

if %DLLS_FOUND% equ 0 (
    echo [WARN] Nenhuma DLL encontrada. Testes serao compilados mas falharao.
    echo.
)

REM Compilar
echo Compilando testes CUDA...
echo.

set NVCC_FLAGS=-arch=%ARCH%
set NVCC_FLAGS=%NVCC_FLAGS% -Isrc
set NVCC_FLAGS=%NVCC_FLAGS% -LCbuild
set NVCC_FLAGS=%NVCC_FLAGS% -lcudart

if "%BUILD_TYPE%"=="debug" (
    set NVCC_FLAGS=%NVCC_FLAGS% -G -g
    echo [INFO] Build DEBUG com simbolos
) else (
    set NVCC_FLAGS=%NVCC_FLAGS% -O3
    echo [INFO] Build RELEASE otimizado
)

REM Executar NVCC
%NVCC% %NVCC_FLAGS% -o %OUTPUT_EXE% %TEST_DIR%\test_correctness_cuda.cu

if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERRO] Compilacao falhou!
    exit /b 1
)

echo.
echo =============================================================================
echo BUILD COMPLETO
echo =============================================================================
echo.
echo Output: %OUTPUT_EXE%
echo.
echo Para executar os testes:
echo   %OUTPUT_EXE%
echo.
echo Ou para executar com verbose:
echo   %OUTPUT_EXE% --verbose
echo.

endlocal
