@echo off
REM ============================================================================
REM Build Script para Flash Attention Integrated Kernels
REM ============================================================================
REM Uso: build_integrated.bat [Release^|Debug]
REM Exemplo: build_integrated.bat Release
REM ============================================================================

setlocal enabledelayedexpansion

REM Configurações
set BUILD_TYPE=%1
if "%BUILD_TYPE%"=="" set BUILD_TYPE=Release
set SCRIPT_DIR=%~dp0
set BUILD_DIR=%SCRIPT_DIR%build_integrated

echo.
echo ===============================================================================
echo Flash Attention Integrated - Build Script
echo ===============================================================================
echo Build Type: %BUILD_TYPE%
echo Build Directory: %BUILD_DIR%
echo.

REM Criar diretório de build
if not exist "%BUILD_DIR%" mkdir "%BUILD_DIR%"
if errorlevel 1 (
    echo ERRO: Falha ao criar diretório de build
    exit /b 1
)

cd "%BUILD_DIR%"

REM Detectar Visual Studio
echo Detectando Visual Studio...
where cmake >nul 2>&1
if errorlevel 1 (
    echo ERRO: CMake não encontrado. Instale do https://cmake.org/download/
    exit /b 1
)

where nvcc >nul 2>&1
if errorlevel 1 (
    echo ERRO: NVCC não encontrado. Instale CUDA do https://developer.nvidia.com/cuda-downloads
    exit /b 1
)

echo CMake: 
cmake --version | findstr /C:"version"
echo NVCC:
nvcc --version | findstr /C:"release"
echo.

REM Configurar build com Visual Studio 2022
echo Configurando build com CMake...
cmake -G "Visual Studio 17 2022" -A x64 ..

if errorlevel 1 (
    echo.
    echo ERRO: Falha na configuração do CMake
    echo.
    echo Tentativa alternativa com Ninja:
    echo cmake -G Ninja -DCMAKE_CUDA_COMPILER=nvcc ..
    exit /b 1
)

echo.
echo Construindo bibliotecas...
cmake --build . --config %BUILD_TYPE% --verbose

if errorlevel 1 (
    echo.
    echo ERRO: Falha na compilação
    exit /b 1
)

echo.
echo ===============================================================================
echo Build Concluído com Sucesso!
echo ===============================================================================
echo.
echo Arquivos gerados:
dir /b *.dll *.lib *.exp 2>nul
echo.
echo Diretório de saída: %BUILD_DIR%
echo.
echo Para testar:
echo   1. Copie as DLLs para src/inference_pio/plugins/flash_attention/
echo   2. Execute os testes Python existentes
echo.

REM Copiar DLLs para diretório principal
echo Copiando DLLs para diretório principal...
copy /Y *.dll "%SCRIPT_DIR%" >nul
copy /Y *.lib "%SCRIPT_DIR%" >nul
copy /Y *.exp "%SCRIPT_DIR%" >nul

echo.
echo Build completo!
endlocal
exit /b 0
