@echo off
REM =============================================================================
REM Build Script - CUDA DLLs para sm_61 (Pascal)
REM =============================================================================
REM Arquitetura: sm_61 (Pascal) - GTX 10xx, RTX 3050 Mobile, etc.
REM CUDA: 12.9
REM Target: cuda_kernels_sm61.dll, cuda_norm_sm61.dll, cuda_attention_sm61.dll
REM
REM Uso: build_sm61.bat
REM =============================================================================

setlocal EnableDelayedExpansion

REM Configurações
set CUDA_ARCH=sm_61
set CUDA_PATH_DEFAULT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9
set NVCC=%CUDA_PATH_DEFAULT%\bin\nvcc.exe
set OUTPUT_DIR=%~dp0build\sm61
set SOURCE_DIR=%~dp0

REM Verificar se NVCC existe
if not exist "%NVCC%" (
    echo ERRO: NVCC nao encontrado em %NVCC%
    echo Verifique se CUDA Toolkit 12.9 esta instalado
    exit /b 1
)

echo =============================================================================
echo Build CUDA DLLs - sm_61 (Pascal)
echo =============================================================================
echo.

REM Criar diretório de output
if not exist "%OUTPUT_DIR%" mkdir "%OUTPUT_DIR%"

REM Flags de compilação
set COMMON_FLAGS=-arch=%CUDA_ARCH% -O3 --use_fast_math -Xcompiler "/O2"
set DEBUG_FLAGS=-arch=%CUDA_ARCH% -G -g -Xcompiler "/Zi"

REM =============================================================================
REM 1. cuda_kernels_sm61.dll (MLP operations - SwiGLU)
REM =============================================================================
echo [1/3] Compilando cuda_kernels_sm61.dll...
"%NVCC%" %COMMON_FLAGS% ^
    -shared ^
    -o "%OUTPUT_DIR%\cuda_kernels_sm61.dll" ^
    "%SOURCE_DIR%\cuda_kernels.cu" ^
    -lcudart

if errorlevel 1 (
    echo ERRO: Falha ao compilar cuda_kernels_sm61.dll
    exit /b 1
)
echo OK: cuda_kernels_sm61.dll criada

REM =============================================================================
REM 2. cuda_norm_sm61.dll (RMSNorm operations - normalization_custom)
REM =============================================================================
echo [2/3] Compilando cuda_norm_sm61.dll...
"%NVCC%" %COMMON_FLAGS% ^
    -shared ^
    -o "%OUTPUT_DIR%\cuda_norm_sm61.dll" ^
    "%SOURCE_DIR%\normalization_custom.cu" ^
    -I"%SOURCE_DIR%" ^
    -lcudart

if errorlevel 1 (
    echo ERRO: Falha ao compilar cuda_norm_sm61.dll
    exit /b 1
)
echo OK: cuda_norm_sm61.dll criada

REM =============================================================================
REM 3. cuda_attention_sm61.dll (Attention operations)
REM =============================================================================
echo [3/3] Compilando cuda_attention_sm61.dll...
"%NVCC%" %COMMON_FLAGS% ^
    -shared ^
    -o "%OUTPUT_DIR%\cuda_attention_sm61.dll" ^
    "%SOURCE_DIR%\cuda_attention.cu" ^
    -I"%SOURCE_DIR%" ^
    -lcudart

if errorlevel 1 (
    echo ERRO: Falha ao compilar cuda_attention_sm61.dll
    exit /b 1
)
echo OK: cuda_attention_sm61.dll criada

REM =============================================================================
REM Copiar DLLs para diretório lib
REM =============================================================================
echo.
echo Copiando DLLs para lib/...
copy /Y "%OUTPUT_DIR%\cuda_kernels_sm61.dll" "%SOURCE_DIR%lib\" >nul
copy /Y "%OUTPUT_DIR%\cuda_norm_sm61.dll" "%SOURCE_DIR%lib\" >nul
copy /Y "%OUTPUT_DIR%\cuda_attention_sm61.dll" "%SOURCE_DIR%lib\" >nul

echo.
echo =============================================================================
echo Build concluido com sucesso!
echo =============================================================================
echo Arquitetura: %CUDA_ARCH%
echo DLLs criadas:
echo   - cuda_kernels_sm61.dll
echo   - cuda_norm_sm61.dll
echo   - cuda_attention_sm61.dll
echo.
