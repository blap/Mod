@echo off
REM =============================================================================
REM FLASH ATTENTION - BUILD SCRIPT (WINDOWS)
REM =============================================================================
REM
REM Script de build para compilar todas as versões do Flash Attention.
REM
REM Requisitos:
REM - CUDA Toolkit 12.9+
REM - Visual Studio 2019 ou superior
REM - Python 3.8+ (opcional, para validação)
REM
REM Uso:
REM   build_flash_attention.bat [opções]
REM
REM Opções:
REM   clean       - Limpar arquivos de build anteriores
REM   fa1         - Build apenas FA1
REM   fa2         - Build apenas FA2
REM   fa3         - Build apenas FA3
REM   all         - Build todas as versões (padrão)
REM   debug       - Build com debug symbols
REM   release     - Build otimizado (padrão)
REM
REM Saída:
REM   build/flash_attention_v1.dll
REM   build/flash_attention_v2.dll
REM   build/flash_attention_v3.dll
REM   build/flash_attention_unified.dll
REM
REM Autor: Inference PIO Team
REM Data: 2026-03-16
REM =============================================================================

setlocal EnableDelayedExpansion

REM =============================================================================
REM CONFIGURAÇÕES
REM =============================================================================

REM Diretórios
set SCRIPT_DIR=%~dp0
set BUILD_DIR=%SCRIPT_DIR%build
set SRC_DIR=%SCRIPT_DIR%
set CUDA_DIR=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9

REM Verificar se CUDA_DIR existe
if not exist "%CUDA_DIR%" (
    echo [ERRO] CUDA Toolkit não encontrado em %CUDA_DIR%
    echo [INFO] Atualize a variável CUDA_DIR neste script
    exit /b 1
)

REM Adicionar CUDA ao PATH
set PATH=%CUDA_DIR%\bin;%PATH%
set INCLUDE=%CUDA_DIR%\include;%INCLUDE%
set LIB=%CUDA_DIR%\lib;%LIB%

REM Compilador NVCC
set NVCC=nvcc

REM Arquiteturas alvo (sm_61 = GTX 10xx Pascal)
set ARCHITECTURES=-gencode arch=compute_61,code=sm_61 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86

REM Flags de compilação
set COMMON_FLAGS=-std=c++14 -Xcompiler "/O2 /EHsc /W3"
set DEBUG_FLAGS=-G -g -Xcompiler "/Od /Zi"
set RELEASE_FLAGS=-O3 -use_fast_math

REM Modo de build (padrão: release)
set BUILD_MODE=release

REM =============================================================================
REM PARSE DE ARGUMENTOS
REM =============================================================================

set BUILD_FA1=true
set BUILD_FA2=true
set BUILD_FA3=true
set BUILD_UNIFIED=true
set CLEAN=false

if "%~1"=="" goto default_build

:parse_args
if /i "%~1"=="clean" set CLEAN=true
if /i "%~1"=="fa1" set BUILD_FA2=false & set BUILD_FA3=false & set BUILD_UNIFIED=false
if /i "%~1"=="fa2" set BUILD_FA1=false & set BUILD_FA3=false & set BUILD_UNIFIED=false
if /i "%~1"=="fa3" set BUILD_FA1=false & set BUILD_FA2=false & set BUILD_UNIFIED=false
if /i "%~1"=="all" set BUILD_FA1=true & set BUILD_FA2=true & set BUILD_FA3=true & set BUILD_UNIFIED=true
if /i "%~1"=="debug" set BUILD_MODE=debug
if /i "%~1"=="release" set BUILD_MODE=release

shift
if not "%~1"=="" goto parse_args

:default_build

REM =============================================================================
REM PREPARAÇÃO
REM =============================================================================

echo.
echo =============================================================================
echo FLASH ATTENTION BUILD
echo =============================================================================
echo.
echo Configurações:
echo   CUDA:        %CUDA_DIR%
echo   Build Mode:  %BUILD_MODE%
echo   Build FA1:   %BUILD_FA1%
echo   Build FA2:   %BUILD_FA2%
echo   Build FA3:   %BUILD_FA3%
echo   Build Unified: %BUILD_UNIFIED%
echo.

REM Criar diretório de build
if not exist "%BUILD_DIR%" mkdir "%BUILD_DIR%"

REM Clean se solicitado
if "%CLEAN%"=="true" (
    echo [INFO] Limpando arquivos de build anteriores...
    del /Q "%BUILD_DIR%\*.dll" "%BUILD_DIR%\*.lib" "%BUILD_DIR%\*.exp" "%BUILD_DIR%\*.obj" 2>nul
    echo [INFO] Clean completo.
    echo.
)

REM Selecionar flags baseado no modo
if "%BUILD_MODE%"=="debug" (
    set OPT_FLAGS=%DEBUG_FLAGS%
    echo [INFO] Build mode: DEBUG
) else (
    set OPT_FLAGS=%RELEASE_FLAGS%
    echo [INFO] Build mode: RELEASE
)

echo.

REM =============================================================================
REM BUILD FLASH ATTENTION V1
REM =============================================================================

if "%BUILD_FA1%"=="true" (
    echo [BUILD] Flash Attention V1...
    
    %NVCC% %COMMON_FLAGS% %OPT_FLAGS% %ARCHITECTURES% ^
        -I"%SRC_DIR%" ^
        -shared -o "%BUILD_DIR%\flash_attention_v1.dll" ^
        "%SRC_DIR%flash_attention_1.cu" ^
        -lcudart
    
    if errorlevel 1 (
        echo [ERRO] Falha ao compilar Flash Attention V1
        exit /b 1
    ) else (
        echo [SUCESSO] flash_attention_v1.dll compilado
    )
    echo.
)

REM =============================================================================
REM BUILD FLASH ATTENTION V2
REM =============================================================================

if "%BUILD_FA2%"=="true" (
    echo [BUILD] Flash Attention V2...
    
    %NVCC% %COMMON_FLAGS% %OPT_FLAGS% %ARCHITECTURES% ^
        -I"%SRC_DIR%" ^
        -shared -o "%BUILD_DIR%\flash_attention_v2.dll" ^
        "%SRC_DIR%flash_attention_2.cu" ^
        -lcudart
    
    if errorlevel 1 (
        echo [ERRO] Falha ao compilar Flash Attention V2
        exit /b 1
    ) else (
        echo [SUCESSO] flash_attention_v2.dll compilado
    )
    echo.
)

REM =============================================================================
REM BUILD FLASH ATTENTION V3
REM =============================================================================

if "%BUILD_FA3%"=="true" (
    echo [BUILD] Flash Attention V3...
    
    %NVCC% %COMMON_FLAGS% %OPT_FLAGS% %ARCHITECTURES% ^
        -I"%SRC_DIR%" ^
        -shared -o "%BUILD_DIR%\flash_attention_v3.dll" ^
        "%SRC_DIR%flash_attention_3.cu" ^
        -lcudart
    
    if errorlevel 1 (
        echo [ERRO] Falha ao compilar Flash Attention V3
        exit /b 1
    ) else (
        echo [SUCESSO] flash_attention_v3.dll compilado
    )
    echo.
)

REM =============================================================================
REM BUILD UNIFIED (opcional)
REM =============================================================================

if "%BUILD_UNIFIED%"=="true" (
    echo [BUILD] Flash Attention Unified...
    
    REM Criar arquivo unified temporário que inclui todas as versões
    (
        echo #include "flash_attention_1.cu"
        echo #include "flash_attention_2.cu"
        echo #include "flash_attention_3.cu"
    ) > "%BUILD_DIR%\flash_attention_unified_temp.cu"
    
    %NVCC% %COMMON_FLAGS% %OPT_FLAGS% %ARCHITECTURES% ^
        -I"%SRC_DIR%" ^
        -shared -o "%BUILD_DIR%\flash_attention_unified.dll" ^
        "%BUILD_DIR%\flash_attention_unified_temp.cu" ^
        -lcudart
    
    del "%BUILD_DIR%\flash_attention_unified_temp.cu"
    
    if errorlevel 1 (
        echo [ERRO] Falha ao compilar Flash Attention Unified
        exit /b 1
    ) else (
        echo [SUCESSO] flash_attention_unified.dll compilado
    )
    echo.
)

REM =============================================================================
REM VALIDAÇÃO
REM =============================================================================

echo =============================================================================
echo VALIDAÇÃO
echo =============================================================================
echo.

set VALIDATION_OK=true

if "%BUILD_FA1%"=="true" (
    if exist "%BUILD_DIR%\flash_attention_v1.dll" (
        echo [OK] flash_attention_v1.dll
    ) else (
        echo [FALHA] flash_attention_v1.dll não encontrado
        set VALIDATION_OK=false
    )
)

if "%BUILD_FA2%"=="true" (
    if exist "%BUILD_DIR%\flash_attention_v2.dll" (
        echo [OK] flash_attention_v2.dll
    ) else (
        echo [FALHA] flash_attention_v2.dll não encontrado
        set VALIDATION_OK=false
    )
)

if "%BUILD_FA3%"=="true" (
    if exist "%BUILD_DIR%\flash_attention_v3.dll" (
        echo [OK] flash_attention_v3.dll
    ) else (
        echo [FALHA] flash_attention_v3.dll não encontrado
        set VALIDATION_OK=false
    )
)

if "%BUILD_UNIFIED%"=="true" (
    if exist "%BUILD_DIR%\flash_attention_unified.dll" (
        echo [OK] flash_attention_unified.dll
    ) else (
        echo [FALHA] flash_attention_unified.dll não encontrado
        set VALIDATION_OK=false
    )
)

echo.

if "%VALIDATION_OK%"=="true" (
    echo =============================================================================
    echo BUILD COMPLETO COM SUCESSO!
    echo =============================================================================
    echo.
    echo DLLs compilados em: %BUILD_DIR%
    echo.
    echo Próximo passo: Copiar DLLs para o diretório de plugins ou testar com Python
    echo.
    exit /b 0
) else (
    echo =============================================================================
    echo BUILD FALHOU
    echo =============================================================================
    echo.
    exit /b 1
)
