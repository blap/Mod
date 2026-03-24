@echo off
REM =============================================================================
REM BUILD SCRIPT - FLASH ATTENTION OPTIMIZAÇÕES (1-5)
REM =============================================================================
REM
REM Compila as 5 otimizações para sm_61 (Pascal) e executa testes TDD.
REM
REM Requisitos:
REM - CUDA Toolkit 12.9+
REM - NVCC compiler
REM - GPU sm_61 ou superior
REM
REM Uso: build_optimizations.bat
REM =============================================================================

setlocal enabledelayedexpansion

echo =============================================================
echo BUILD - FLASH ATTENTION OPTIMIZAÇÕES (1-5)
echo =============================================================
echo.

REM Encontra NVCC no PATH ou usa localização padrão
where nvcc >nul 2>&1
if %errorlevel% equ 0 (
    set NVCC=nvcc
) else (
    set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9
    set NVCC=%CUDA_PATH%\bin\nvcc.exe
    
    if not exist "%NVCC%" (
        echo [ERRO] NVCC nao encontrado
        echo Verifique a instalacao do CUDA Toolkit 12.9+
        exit /b 1
    )
)

set ARCH=sm_61
set OUTPUT_DIR=build
set SRC_DIR=..\..\src\inference_pio\plugins\flash_attention
set TEST_DIR=.

echo [INFO] NVCC: %NVCC%
echo [INFO] Arquitetura: %ARCH%
echo.

REM Cria diretorio de output
if not exist "%OUTPUT_DIR%" mkdir "%OUTPUT_DIR%"

REM =============================================================================
REM COMPILA TESTES TDD (standalone - inclui otimizações diretamente)
REM =============================================================================

echo --- COMPILANDO TESTES TDD ---

set TEST_CU=%TEST_DIR%\test_optimizations_1_5.cu
set TEST_EXE=%OUTPUT_DIR%\test_optimizations_1_5.exe

"%NVCC%" ^
    -arch=%ARCH% ^
    -Xcompiler "/EHsc /O2 /MD" ^
    -o "%TEST_EXE%" ^
    "%TEST_CU%" ^
    -I"%SRC_DIR%" ^
    -lcudart ^
    -std=c++14

if errorlevel 1 (
    echo.
    echo [ERRO] Falha ao compilar testes
    echo.
    echo Possiveis causas:
    echo 1. CUDA Toolkit nao instalado
    echo 2. Versao do CUDA inferior a 12.9
    echo 3. Erros de sintaxe no codigo
    exit /b 1
)

echo [SUCCESS] Testes compilados: %TEST_EXE%
echo.

REM =============================================================================
REM EXECUTA TESTES
REM =============================================================================

echo --- EXECUTANDO TESTES ---
echo.

"%TEST_EXE%"

set TEST_RESULT=%errorlevel%

if %TEST_RESULT% neq 0 (
    echo.
    echo [FAIL] Alguns testes falharam (codigo %TEST_RESULT%)
    exit /b %TEST_RESULT%
)

echo.
echo =============================================================
echo BUILD COMPLETO COM SUCESSO
echo =============================================================

endlocal
exit /b 0
