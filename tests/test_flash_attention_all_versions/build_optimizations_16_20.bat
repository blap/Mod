@echo off
REM =============================================================================
REM BUILD SCRIPT - FLASH ATTENTION OTIMIZAÇÕES 16-20 (SINCRONIZAÇÃO E MEMÓRIA)
REM =============================================================================
REM
REM Script de build para as 5 otimizações de sincronização e memória:
REM 16. Cooperative Groups - API moderna de sync
REM 17. Device-Side Launch - Kernels lançam kernels
REM 18. Peer-to-Peer Memory Copy - GPU-direct P2P
REM 19. L1 Cache Hint (__ldg) - Read-only cache
REM 20. Shared Memory Banking Otimizado - Padding anti-conflicts
REM
REM Arquitetura alvo: sm_61 (Pascal)
REM CUDA: 12.9+
REM
REM Autor: Inference PIO Team
REM Data: 2026-03-20
REM =============================================================================

setlocal enabledelayedexpansion

REM Configurações
set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9
set ARCH=sm_61
set SOURCE_DIR=%~dp0..\..\..\src\inference_pio\plugins\flash_attention
set TEST_DIR=%~dp0
set BUILD_DIR=%~dp0build
set OUTPUT_DLL=%BUILD_DIR%\flash_attention_sync_memory.dll
set OUTPUT_EXE=%BUILD_DIR%\test_optimizations_16_20.exe

REM Cria diretório de build
if not exist "%BUILD_DIR%" mkdir "%BUILD_DIR%"
echo [INFO] Diretório de build: %BUILD_DIR%

REM Verifica nvcc
where nvcc >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERRO] nvcc não encontrado no PATH
    echo [INFO] Adicione %CUDA_PATH%\bin ao PATH ou execute do Developer Command Prompt
    exit /b 1
)

echo [INFO] Compilando Flash Attention Otimizações 16-20 para %ARCH%...
echo.

REM =============================================================================
REM COMPILA DLL PRINCIPAL
REM =============================================================================
echo [PASSO 1] Compilando flash_attention_sync_memory.cu...

nvcc ^
    -arch=%ARCH% ^
    -rdc=true ^
    -shared ^
    -Xcompiler -MD ^
    -I"%SOURCE_DIR%" ^
    -I"%CUDA_PATH%\include" ^
    -L"%CUDA_PATH%\lib\x64" ^
    -lcudart ^
    -o "%OUTPUT_DLL%" ^
    "%SOURCE_DIR%\flash_attention_sync_memory.cu" 2>&1

if %ERRORLEVEL% neq 0 (
    echo [ERRO] Falha ao compilar DLL
    exit /b 1
)

echo [SUCESSO] DLL compilada: %OUTPUT_DLL%
echo.

REM =============================================================================
REM COMPILA TESTES
REM =============================================================================
echo [PASSO 2] Compilando test_optimizations_16_20.cu...

nvcc ^
    -arch=%ARCH% ^
    -rdc=true ^
    -I"%SOURCE_DIR%" ^
    -I"%CUDA_PATH%\include" ^
    -L"%CUDA_PATH%\lib\x64" ^
    -lcudart ^
    -o "%OUTPUT_EXE%" ^
    "%TEST_DIR%\test_optimizations_16_20.cu" ^
    -L"%BUILD_DIR%" ^
    -lflash_attention_sync_memory 2>&1

if %ERRORLEVEL% neq 0 (
    echo [ERRO] Falha ao compilar testes
    echo [INFO] Tentando compilar sem link dinâmico...

    REM Tenta compilar com include direto do source
    nvcc ^
        -arch=%ARCH% ^
        -rdc=true ^
        -I"%SOURCE_DIR%" ^
        -I"%CUDA_PATH%\include" ^
        -L"%CUDA_PATH%\lib\x64" ^
        -lcudart ^
        -o "%OUTPUT_EXE%" ^
        "%TEST_DIR%\test_optimizations_16_20.cu" ^
        "%SOURCE_DIR%\flash_attention_sync_memory.cu" 2>&1

    if %ERRORLEVEL% neq 0 (
        echo [ERRO] Falha ao compilar testes
        exit /b 1
    )
)

echo [SUCESSO] Testes compilados: %OUTPUT_EXE%
echo.

REM =============================================================================
REM EXECUTA TESTES
REM =============================================================================
echo [PASSO 3] Executando testes...
echo.

"%OUTPUT_EXE%"

if %ERRORLEVEL% equ 0 (
    echo.
    echo [SUCESSO] Todos os testes passaram!
) else (
    echo.
    echo [ERRO] Alguns testes falharam
    exit /b 1
)

echo.
echo =============================================================================
echo BUILD COMPLETO COM SUCESSO
echo =============================================================================
echo DLL: %OUTPUT_DLL%
echo EXE: %OUTPUT_EXE%
echo.

endlocal
exit /b 0
