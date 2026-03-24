@echo off
REM =============================================================================
REM FLASH ATTENTION PASCAL - BUILD SCRIPT (SM_61)
REM =============================================================================
REM Build para arquitetura Pascal (sm_61) - GTX 10xx, MX330
REM CUDA: 12.9+
REM =============================================================================

setlocal EnableDelayedExpansion

REM Configurações
set SCRIPT_DIR=%~dp0
set BUILD_DIR=%SCRIPT_DIR%build
set SRC_DIR=%SCRIPT_DIR%
set CUDA_DIR=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9
set NVCC=nvcc

REM Verificar CUDA
if not exist "%CUDA_DIR%" (
    echo [ERRO] CUDA Toolkit nao encontrado
    exit /b 1
)

set PATH=%CUDA_DIR%\bin;%PATH%

REM Arquitetura Pascal sm_61
set ARCH=-gencode arch=compute_61,code=sm_61
set COMMON=-std=c++14 -Xcompiler "/O2 /EHsc /W3"
set RELEASE=-O3 -use_fast_math -maxrregcount=63

echo.
echo =============================================================================
echo FLASH ATTENTION PASCAL BUILD (SM_61)
echo =============================================================================
echo.

REM Criar diretório build
if not exist "%BUILD_DIR%" mkdir "%BUILD_DIR%"

REM Limpar build anterior
echo [INFO] Limpando build anterior...
del /Q "%BUILD_DIR%\*.dll" "%BUILD_DIR%\*.lib" "%BUILD_DIR%\*.exp" "%BUILD_DIR%\*.obj" 2>nul

echo.
echo [BUILD] Compilando kernels Pascal...
echo.

REM =============================================================================
REM BUILD FLASH ATTENTION PASCAL DLL
REM =============================================================================
echo [1/2] Flash Attention Pascal DLL...

%NVCC% %COMMON% %RELEASE% %ARCH% -I"%SRC_DIR%" -shared -o "%BUILD_DIR%\flash_attention_pascal.dll" "%SRC_DIR%\flash_attention_pascal.cu" -DEF:"%SRC_DIR%\flash_attention_pascal.def" -lcudart
if errorlevel 1 ( 
    echo [ERRO] Flash Attention Pascal failed
    exit /b 1 
)
echo       [OK] flash_attention_pascal.dll

REM =============================================================================
REM BUILD FLASH ATTENTION PASCAL OPTIMIZED DLL
REM =============================================================================
echo [2/2] Flash Attention Pascal Optimized DLL...

%NVCC% %COMMON% %RELEASE% %ARCH% -I"%SRC_DIR%" -shared -o "%BUILD_DIR%\flash_attention_pascal_optimized.dll" "%SRC_DIR%\flash_attention_pascal_optimized.cu" -DEF:"%SRC_DIR%\flash_attention_pascal_optimized.def" -lcudart
if errorlevel 1 ( 
    echo [ERRO] Flash Attention Pascal Optimized failed
    exit /b 1 
)
echo       [OK] flash_attention_pascal_optimized.dll

REM =============================================================================
REM VALIDACAO
REM =============================================================================
echo.
echo =============================================================================
echo VALIDACAO
echo =============================================================================
echo.

set VALIDATION_OK=true

for %%f in (flash_attention_pascal.dll flash_attention_pascal_optimized.dll) do (
    if exist "%BUILD_DIR%\%%f" (
        echo [OK] %%f
    ) else (
        echo [FALHA] %%f nao encontrado
        set VALIDATION_OK=false
    )
)

echo.

if "%VALIDATION_OK%"=="true" (
    echo =============================================================================
    echo BUILD PASCAL COMPLETO COM SUCESSO!
    echo =============================================================================
    echo.
    echo DLLs em: %BUILD_DIR%
    echo.
    exit /b 0
) else (
    echo =============================================================================
    echo BUILD PASCAL FALHOU
    echo =============================================================================
    exit /b 1
)
