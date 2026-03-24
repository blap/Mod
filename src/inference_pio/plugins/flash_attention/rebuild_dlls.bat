@echo off
setlocal EnableDelayedExpansion

REM ============================================================================
REM REBUILD FLASH ATTENTION PASCAL DLLs
REM Target: sm_61 (Pascal - GTX 10xx, MX330)
REM CUDA: 12.9
REM ============================================================================

REM Configuracao do CUDA
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
set "PATH=%CUDA_PATH%\bin;%PATH%"

REM Diretorios
set "SCRIPT_DIR=%~dp0"
set "BUILD_DIR=%SCRIPT_DIR%build"

REM Criar diretorio de build
if not exist "%BUILD_DIR%" mkdir "%BUILD_DIR%"

echo ============================================================================
echo REBUILD FLASH ATTENTION PASCAL DLLs
echo ============================================================================
echo.
echo Target Architecture: sm_61 (Pascal)
echo CUDA Version: 12.9
echo Build Directory: %BUILD_DIR%
echo.

REM ============================================================================
REM [1/3] Compilar flash_attention_pascal.dll
REM ============================================================================
echo [1/3] Compiling flash_attention_pascal.dll...
nvcc -arch=sm_61 -O3 -use_fast_math -ftz=true ^
    -shared -o "%BUILD_DIR%\flash_attention_pascal.dll" ^
    "%SCRIPT_DIR%flash_attention_pascal.cu" ^
    -L"%CUDA_PATH%\lib\x64" -lcudart ^
    -Xcompiler "/wd4819"

if errorlevel 1 (
    echo [ERROR] Failed to compile flash_attention_pascal.dll
    exit /b 1
)
echo [OK] flash_attention_pascal.dll compiled

REM ============================================================================
REM [2/3] Compilar flash_attention_pascal_optimized.dll
REM ============================================================================
echo.
echo [2/3] Compiling flash_attention_pascal_optimized.dll...
nvcc -arch=sm_61 -O3 -use_fast_math -ftz=true ^
    -shared -o "%BUILD_DIR%\flash_attention_pascal_optimized.dll" ^
    "%SCRIPT_DIR%flash_attention_pascal_optimized.cu" ^
    -L"%CUDA_PATH%\lib\x64" -lcudart ^
    -Xcompiler "/wd4819"

if errorlevel 1 (
    echo [ERROR] Failed to compile flash_attention_pascal_optimized.dll
    exit /b 1
)
echo [OK] flash_attention_pascal_optimized.dll compiled

REM ============================================================================
REM [3/3] Compilar flash_attention_pascal_v3.dll
REM ============================================================================
echo.
echo [3/3] Compiling flash_attention_pascal_v3.dll...
nvcc -arch=sm_61 -O3 -use_fast_math -ftz=true ^
    -shared -o "%BUILD_DIR%\flash_attention_pascal_v3.dll" ^
    "%SCRIPT_DIR%flash_attention_pascal_v3.cu" ^
    -L"%CUDA_PATH%\lib\x64" -lcudart ^
    -Xcompiler "/wd4819"

if errorlevel 1 (
    echo [ERROR] Failed to compile flash_attention_pascal_v3.dll
    exit /b 1
)
echo [OK] flash_attention_pascal_v3.dll compiled

REM ============================================================================
REM Verificar exports
REM ============================================================================
echo.
echo ============================================================================
echo VERIFYING EXPORTS
echo ============================================================================
echo.

echo --- flash_attention_pascal.dll ---
dumpbin /exports "%BUILD_DIR%\flash_attention_pascal.dll" | findstr /C:"flash"
echo.

echo --- flash_attention_pascal_optimized.dll ---
dumpbin /exports "%BUILD_DIR%\flash_attention_pascal_optimized.dll" | findstr /C:"flash"
echo.

echo --- flash_attention_pascal_v3.dll ---
dumpbin /exports "%BUILD_DIR%\flash_attention_pascal_v3.dll" | findstr /C:"flash"
echo.

REM ============================================================================
REM Verificar tamanhos
REM ============================================================================
echo ============================================================================
echo FILE SIZES
echo ============================================================================
echo.

for %%F in ("%BUILD_DIR%\flash_attention_pascal.dll" "%BUILD_DIR%\flash_attention_pascal_optimized.dll" "%BUILD_DIR%\flash_attention_pascal_v3.dll") do (
    echo %%~zF bytes - %%~nxF
)

echo.
echo ============================================================================
echo BUILD COMPLETED SUCCESSFULLY!
echo ============================================================================
