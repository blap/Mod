@echo off
REM =============================================================================
REM BUILD SCRIPT - SpeculativeDecoder DLL
REM =============================================================================
REM 
REM Este script compila a DLL SpeculativeDecoder para Windows.
REM 
REM Requisitos:
REM - Visual Studio Build Tools (MSVC)
REM - PATH configurado com vcvarsall.bat
REM 
REM Uso:
REM   build.bat
REM   build.bat release  (para build otimizado)
REM   build.bat debug    (para build com debug symbols)
REM =============================================================================

setlocal enabledelayedexpansion

echo.
echo ================================================================================
echo   BUILD - SpeculativeDecoder DLL
echo ================================================================================
echo.

REM Configurar diretório
set SCRIPT_DIR=%~dp0
set SOURCE_FILE=%SCRIPT_DIR%speculative_decoder.cpp
set OUTPUT_DLL=%SCRIPT_DIR%speculative_decoder.dll

REM Verificar se arquivo fonte existe
if not exist "%SOURCE_FILE%" (
    echo [ERRO] Arquivo fonte nao encontrado: %SOURCE_FILE%
    echo.
    exit /b 1
)

REM Determinar modo de build
set BUILD_MODE=release
if not "%1"=="" (
    set BUILD_MODE=%1
)

echo [INFO] Modo de build: %BUILD_MODE%
echo [INFO] Fonte: %SOURCE_FILE%
echo [INFO] Output: %OUTPUT_DLL%
echo.

REM Configurar compilador
set COMPILER_FLAGS=/LD /W4 /EHsc

if "%BUILD_MODE%"=="debug" (
    echo [INFO] Config: Debug (sem otimizacao, com debug symbols)
    set COMPILER_FLAGS=%COMPILER_FLAGS% /Od /Zi /DEBUG
) else (
    echo [INFO] Config: Release (otimizado)
    set COMPILER_FLAGS=%COMPILER_FLAGS% /O2 /arch:AVX2
)

echo.
echo [INFO] Compilando...
echo.

REM Tentar compilar
cl %COMPILER_FLAGS% "%SOURCE_FILE%" /Fe"%OUTPUT_DLL%"

REM Verificar resultado
if %ERRORLEVEL% neq 0 (
    echo.
    echo ================================================================================
    echo   BUILD FALHOU
    echo ================================================================================
    echo.
    echo Verifique:
    echo   1. Visual Studio Build Tools instalado
    echo   2. PATH configurado (vcvarsall.bat executado)
    echo   3. Erros de compilacao acima
    echo.
    exit /b 1
)

REM Verificar se DLL foi criada
if not exist "%OUTPUT_DLL%" (
    echo.
    echo ================================================================================
    echo   BUILD FALHOU - DLL nao criada
    echo ================================================================================
    echo.
    exit /b 1
)

echo.
echo ================================================================================
echo   BUILD COMPLETO COM SUCESSO
echo ================================================================================
echo.
echo DLL criada: %OUTPUT_DLL%
echo.

REM Listar arquivos criados
echo Arquivos criados:
dir /B %SCRIPT_DIR%*.dll %SCRIPT_DIR%*.lib %SCRIPT_DIR%*.exp 2>nul

echo.
echo Proximos passos:
echo   1. Executar testes: python tests\test_speculative_decoder.py -v
echo   2. Executar benchmark: python benchmarks\benchmark_speculative_decode.py
echo.

endlocal
