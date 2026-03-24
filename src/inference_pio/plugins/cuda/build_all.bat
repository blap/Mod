@echo off
REM =============================================================================
REM Build All CUDA DLLs - Todas Arquiteturas
REM =============================================================================
REM Este script compila DLLs CUDA para todas arquiteturas suportadas:
REM - sm_61 (Pascal)
REM - sm_75 (Turing)
REM - sm_86 (Ampere)
REM - sm_89 (Ada)
REM
REM Uso: build_all.bat
REM =============================================================================

setlocal EnableDelayedExpansion

echo =============================================================================
echo Build CUDA DLLs - Todas Arquiteturas
echo =============================================================================
echo.

REM Verificar se NVCC existe
set CUDA_PATH_DEFAULT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9
set NVCC=%CUDA_PATH_DEFAULT%\bin\nvcc.exe

if not exist "%NVCC%" (
    echo ERRO: NVCC nao encontrado em %NVCC%
    echo Verifique se CUDA Toolkit 12.9 esta instalado
    echo.
    echo Para instalar:
    echo   1. Download em https://developer.nvidia.com/cuda-toolkit
    echo   2. Instale CUDA Toolkit 12.9
    echo   3. Execute este script novamente
    exit /b 1
)

echo NVCC encontrado: %NVCC%
echo.

REM Contador de sucesso/falha
set SUCCESS=0
set FAILED=0

REM =============================================================================
REM Build sm_61 (Pascal)
REM =============================================================================
echo [1/4] Build sm_61 (Pascal)...
call "%~dp0build_sm61.bat"
if errorlevel 1 (
    echo FALHA: build_sm61.bat
    set /a FAILED+=1
) else (
    echo OK: sm_61
    set /a SUCCESS+=1
)
echo.

REM =============================================================================
REM Build sm_75 (Turing)
REM =============================================================================
echo [2/4] Build sm_75 (Turing)...
call "%~dp0build_sm75.bat"
if errorlevel 1 (
    echo FALHA: build_sm75.bat
    set /a FAILED+=1
) else (
    echo OK: sm_75
    set /a SUCCESS+=1
)
echo.

REM =============================================================================
REM Build sm_86 (Ampere)
REM =============================================================================
echo [3/4] Build sm_86 (Ampere)...
call "%~dp0build_sm86.bat"
if errorlevel 1 (
    echo FALHA: build_sm86.bat
    set /a FAILED+=1
) else (
    echo OK: sm_86
    set /a SUCCESS+=1
)
echo.

REM =============================================================================
REM Build sm_89 (Ada)
REM =============================================================================
echo [4/4] Build sm_89 (Ada)...
call "%~dp0build_sm89.bat"
if errorlevel 1 (
    echo FALHA: build_sm89.bat
    set /a FAILED+=1
) else (
    echo OK: sm_89
    set /a SUCCESS+=1
)
echo.

REM =============================================================================
REM Resumo
REM =============================================================================
echo =============================================================================
echo Resumo do Build
echo =============================================================================
echo Sucesso: %SUCCESS%/4
echo Falhas: %FAILED%/4
echo.

if %FAILED% EQU 0 (
    echo TODOS BUILDS COMPLETADOS COM SUCESSO!
    echo.
    echo DLLs criadas em src/inference_pio/plugins/cuda/lib/:
    echo   - cuda_kernels_sm61.dll
    echo   - cuda_norm_sm61.dll
    echo   - cuda_attention_sm61.dll
    echo   - cuda_kernels_sm75.dll
    echo   - cuda_norm_sm75.dll
    echo   - cuda_attention_sm75.dll
    echo   - cuda_kernels_sm86.dll
    echo   - cuda_norm_sm86.dll
    echo   - cuda_attention_sm86.dll
    echo   - cuda_kernels_sm89.dll
    echo   - cuda_norm_sm89.dll
    echo   - cuda_attention_sm89.dll
    echo.
    exit /b 0
) else (
    echo ALGUNS BUILDS FALHARAM
    echo Verifique logs acima para detalhes
    exit /b 1
)
