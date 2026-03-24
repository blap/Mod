@echo off
REM =============================================================================
REM TMA/WGMMA/PIPELINE EMULATION - BUILD & TEST SCRIPT
REM =============================================================================
REM
REM Script de build para compilar e testar os emuladores TMA, WGMMMA e Pipeline.
REM
REM Requisitos:
REM - CUDA Toolkit 12.9+
REM - Visual Studio 2019 ou superior
REM - sm_61 (Pascal) ou superior
REM
REM Uso:
REM   build_emulation.bat [opções]
REM
REM Opções:
REM   build    - Apenas compilar (padrão)
REM   test     - Compilar e executar testes
REM   clean    - Limpar arquivos de build
REM
REM Saída:
REM   build/test_emulation.exe
REM
REM Autor: Inference PIO Team
REM Data: 2026-03-16
REM =============================================================================

setlocal EnableDelayedExpansion

REM =============================================================================
REM CONFIGURAÇÕES
REM =============================================================================

set SCRIPT_DIR=%~dp0
set BUILD_DIR=%SCRIPT_DIR%build
set SRC_DIR=%SCRIPT_DIR%
set CUDA_DIR=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9

REM Verificar CUDA
if not exist "%CUDA_DIR%" (
    echo [ERRO] CUDA Toolkit não encontrado em %CUDA_DIR%
    exit /b 1
)

set PATH=%CUDA_DIR%\bin;%PATH%
set NVCC=nvcc

REM Arquitetura Pascal (sm_61)
set ARCHITECTURES=-gencode arch=compute_61,code=sm_61

REM Flags
set COMMON_FLAGS=-std=c++14 -Xcompiler "/O2 /EHsc /W3"
set RELEASE_FLAGS=-O3 -use_fast_math

REM Modo
set MODE=build

REM Parse argumentos
if "%~1"=="" goto default
if /i "%~1"=="build" set MODE=build
if /i "%~1"=="test" set MODE=test
if /i "%~1"=="clean" set MODE=clean

:default

echo.
echo =============================================================================
echo TMA/WGMMA/PIPELINE EMULATION BUILD
echo =============================================================================
echo.
echo CUDA: %CUDA_DIR%
echo Mode: %MODE%
echo.

REM Criar diretório
if not exist "%BUILD_DIR%" mkdir "%BUILD_DIR%"

REM Clean
if "%MODE%"=="clean" (
    echo [INFO] Limpando...
    del /Q "%BUILD_DIR%\test_emulation.exe" "%BUILD_DIR%\*.obj" 2>nul
    echo [INFO] Clean completo.
    goto :EOF
)

REM Build
echo [BUILD] Compilando test_emulation.cu...

%NVCC% %COMMON_FLAGS% %RELEASE_FLAGS% %ARCHITECTURES% ^
    -I"%SRC_DIR%" ^
    -o "%BUILD_DIR%\test_emulation.exe" ^
    "%SRC_DIR%test_emulation.cu" ^
    -lcudart

if errorlevel 1 (
    echo.
    echo [ERRO] Falha na compilação!
    echo.
    echo Verifique:
    echo   1. CUDA Toolkit 12.9+ está instalado
    echo   2. NVCC está no PATH
    echo   3. Headers de emulação estão na pasta correta
    echo.
    exit /b 1
)

echo [SUCESSO] test_emulation.exe compilado
echo.

REM Test
if "%MODE%"=="test" (
    echo =============================================================================
    echo EXECUTANDO TESTES
    echo =============================================================================
    echo.
    
    "%BUILD_DIR%\test_emulation.exe"
    
    if errorlevel 1 (
        echo.
        echo [ERRO] Alguns testes falharam!
        exit /b 1
    ) else (
        echo.
        echo [SUCESSO] Todos os testes passaram!
    )
)

echo.
echo =============================================================================
echo BUILD COMPLETO
echo =============================================================================
echo.
echo Executável: %BUILD_DIR%\test_emulation.exe
echo.
echo Para executar testes: build_emulation.bat test
echo.
