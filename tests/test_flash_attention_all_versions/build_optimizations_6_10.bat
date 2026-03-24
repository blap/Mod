@echo off
REM =============================================================================
REM BUILD SCRIPT - FLASH ATTENTION OTIMIZAÇÕES 6-10
REM =============================================================================
REM
REM Compila as otimizações 6-10 para sm_61 (Pascal)
REM
REM Requisitos:
REM - CUDA Toolkit 12.9+
REM - NVCC compiler
REM - Visual Studio Build Tools (Windows)
REM
REM Uso: build_optimizations_6_10.bat
REM =============================================================================

setlocal enabledelayedexpansion

echo =============================================================================
echo BUILD - FLASH ATTENTION OTIMIZAÇÕES 6-10
echo =============================================================================
echo.

REM Configurações
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
set "NVCC=%CUDA_PATH%\bin\nvcc.exe"
set ARCH=sm_61
set OUTPUT_DIR=build
set SOURCE_DIR=..\..\src\inference_pio\plugins\flash_attention
set TEST_DIR=.

REM Cria diretório de output
if not exist "%OUTPUT_DIR%" mkdir "%OUTPUT_DIR%"

REM Verifica se NVCC existe
if not exist "%NVCC%" (
    echo [ERRO] NVCC nao encontrado em %NVCC%
    echo Verifique se CUDA Toolkit 12.9+ esta instalado.
    exit /b 1
)

echo [INFO] CUDA Path: %CUDA_PATH%
echo [INFO] NVCC: %NVCC%
echo [INFO] Architecture: %ARCH%
echo.

REM =============================================================================
REM COMPILA OTIMIZAÇÕES 6-10 (LIBRARY)
REM =============================================================================

echo =============================================================================
echo COMPILANDO OTIMIZAÇÕES 6-10 (LIBRARY)
echo =============================================================================

set LIB_OUTPUT=%OUTPUT_DIR%\flash_attention_optimizations_6_10.lib

"%NVCC%" -arch=%ARCH% ^
    -c "%SOURCE_DIR%\flash_attention_sparse_recurrent.cu" ^
    -o "%OUTPUT_DIR%\flash_attention_sparse_recurrent.obj" ^
    -Xcompiler "/O2 /W4" ^
    -use_fast_math ^
    -ftz=true ^
    -prec-div=false ^
    -prec-sqrt=false ^
    --std=c++17

if errorlevel 1 (
    echo [ERRO] Falha ao compilar flash_attention_sparse_recurrent.cu
    exit /b 1
)

echo [INFO] Compilacao OK: flash_attention_sparse_recurrent.obj

REM Cria library (apenas objeto)
copy /Y "%OUTPUT_DIR%\flash_attention_sparse_recurrent.obj" "%LIB_OUTPUT%" > nul

echo [INFO] Library criada: %LIB_OUTPUT%
echo.

REM =============================================================================
REM COMPILA TESTES TDD
REM =============================================================================

echo =============================================================================
echo COMPILANDO TESTES TDD
echo =============================================================================

set TEST_OUTPUT=%OUTPUT_DIR%\test_optimizations_6_10.exe

"%NVCC%" -arch=%ARCH% ^
    "test_optimizations_6_10.cu" ^
    -o "%TEST_OUTPUT%" ^
    -Xcompiler "/O2 /W4" ^
    -use_fast_math ^
    -ftz=true ^
    -prec-div=false ^
    -prec-sqrt=false ^
    --std=c++17 ^
    -lcudart

if errorlevel 1 (
    echo [ERRO] Falha ao compilar testes
    exit /b 1
)

echo [INFO] Testes compilados: %TEST_OUTPUT%
echo.

REM =============================================================================
REM EXECUTA TESTES
REM =============================================================================

echo =============================================================================
echo EXECUTANDO TESTES TDD
echo =============================================================================
echo.

"%TEST_OUTPUT%"

if errorlevel 1 (
    echo.
    echo [ERRO] Alguns testes falharam!
    exit /b 1
)

echo.
echo =============================================================================
echo BUILD E TESTES CONCLUÍDOS COM SUCESSO!
echo =============================================================================

endlocal
exit /b 0
