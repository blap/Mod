@echo off
REM =============================================================================
REM BUILD SCRIPT - FLASH ATTENTION OTIMIZAÇÕES 11-15
REM =============================================================================
REM
REM Compila as 5 otimizações de memória e scheduling para sm_61 (Pascal)
REM CUDA 12.9+
REM
REM Uso: build_optimizations_11_15.bat
REM =============================================================================

setlocal enabledelayedexpansion

echo ============================================================
echo BUILD - FLASH ATTENTION OTIMIZAÇÕES 11-15
echo ============================================================
echo.

REM Configurações - usa nvcc do PATH
set NVCC=nvcc
set OUTPUT_DIR=build
set SOURCE_DIR=..\..\src\inference_pio\plugins\flash_attention
set TEST_DIR=.

REM Cria diretório de output
if not exist %OUTPUT_DIR% mkdir %OUTPUT_DIR%

echo [1/3] Verificando CUDA...
where nvcc >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo ERRO: nvcc não encontrado no PATH
    exit /b 1
)

nvcc --version
echo.

echo [2/3] Compilando flash_attention_memory_optimizations.cu...
echo       Target: sm_61 (Pascal)
echo       Otimizações: 11-15
echo.

"%NVCC%" ^
    -arch=sm_61 ^
    -O3 ^
    --use_fast_math ^
    -Xcompiler -O2 ^
    -I%SOURCE_DIR% ^
    -c %SOURCE_DIR%\flash_attention_memory_optimizations.cu ^
    -o %OUTPUT_DIR%\flash_attention_memory_optimizations.obj

if %ERRORLEVEL% neq 0 (
    echo ERRO na compilação do arquivo CUDA
    exit /b 1
)

echo [3/3] Compilando testes test_optimizations_11_15.cu...
echo.

"%NVCC%" ^
    -arch=sm_61 ^
    -O3 ^
    --use_fast_math ^
    -Xcompiler -O2 ^
    -I%SOURCE_DIR% ^
    %OUTPUT_DIR%\flash_attention_memory_optimizations.obj ^
    %TEST_DIR%\test_optimizations_11_15.cu ^
    -o %OUTPUT_DIR%\test_optimizations_11_15.exe ^
    -lcudart

if %ERRORLEVEL% neq 0 (
    echo ERRO na compilação dos testes
    exit /b 1
)

echo.
echo ============================================================
echo BUILD COMPLETO COM SUCESSO!
echo ============================================================
echo.
echo Output:
echo   - %OUTPUT_DIR%\flash_attention_memory_optimizations.obj
echo   - %OUTPUT_DIR%\test_optimizations_11_15.exe
echo.
echo Para executar os testes:
echo   cd %OUTPUT_DIR%
echo   test_optimizations_11_15.exe
echo.

endlocal
