@echo off
REM ============================================================================
REM BUILD SCRIPT - TDD Tests Flash Attention (Pure C++)
REM ============================================================================
REM
REM Este script compila e executa os testes TDD em C++ puro para Flash Attention.
REM Sem dependências externas (pytest, numpy, torch).
REM
REM Requisitos:
REM - CUDA Toolkit 12.9+
REM - NVCC compiler
REM - GPU compatível (sm_61 ou superior)
REM
REM Uso: build_tests.bat
REM
REM Autor: Inference PIO Team
REM Data: 2026-03-16
REM ============================================================================

setlocal enabledelayedexpansion

REM ============================================================================
REM CONFIGURAÇÕES
REM ============================================================================

REM Caminho do CUDA (ajustar conforme instalação)
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"

REM Arquitetura da GPU (sm_61 = GTX 10xx, sm_75 = RTX 20xx, sm_80 = A100, sm_86 = RTX 30xx)
set "CUDA_ARCH=sm_61"

REM Nível de otimização
set "CUDA_OPT=-O3"

REM Nome do executável
set "EXE_NAME=test_flash_attention.exe"

REM Arquivo fonte
set "SRC_FILE=test_flash_attention.cu"

REM ============================================================================
REM VERIFICAÇÕES PRELIMINARES
REM ============================================================================

echo ======================================================================
echo BUILD SCRIPT - TDD Tests Flash Attention (Pure C++)
echo ======================================================================
echo.

REM Verificar se CUDA_PATH existe
if not exist "%CUDA_PATH%" (
    echo [AVISO] CUDA_PATH nao encontrado: %CUDA_PATH%
    echo [INFO] Tentando usar PATH do sistema...
    where nvcc >nul 2>&1
    if errorlevel 1 (
        echo [ERRO] nvcc nao encontrado no PATH!
        echo [INFO] Por favor, instale o CUDA Toolkit ou ajuste CUDA_PATH.
        exit /b 1
    )
    set "NVCC=nvcc"
) else (
    set "NVCC=%CUDA_PATH%\bin\nvcc.exe"
)

REM Verificar se nvcc existe
if not exist "%NVCC%" (
    echo [ERRO] nvcc nao encontrado: %NVCC%
    exit /b 1
)

echo [INFO] NVCC: %NVCC%
echo [INFO] CUDA_ARCH: %CUDA_ARCH%
echo [INFO] Otimizacao: %CUDA_OPT%
echo.

REM Verificar se arquivo fonte existe
if not exist "%SRC_FILE%" (
    echo [ERRO] Arquivo fonte nao encontrado: %SRC_FILE%
    exit /b 1
)

REM ============================================================================
REM COMPILAÇÃO
REM ============================================================================

echo ======================================================================
echo [BUILD] Compilando testes...
echo ======================================================================

REM Opções de compilação
set "NVCC_OPTS=-arch=%CUDA_ARCH% %CUDA_OPT% --use_fast_math"

REM Adicionar warnings
set "NVCC_OPTS=%NVCC_OPTS% -Xcompiler -W3"

REM Adicionar runtime library dinâmica
set "NVCC_OPTS=%NVCC_OPTS% -cudart shared"

echo [CMD] %NVCC% %NVCC_OPTS% -o %EXE_NAME% %SRC_FILE%
echo.

"%NVCC%" %NVCC_OPTS% -o "%EXE_NAME%" "%SRC_FILE%"

if errorlevel 1 (
    echo.
    echo ======================================================================
    echo [ERRO] Compilacao falhou!
    echo ======================================================================
    echo.
    echo Possiveis causas:
    echo - CUDA Toolkit nao instalado corretamente
    echo - Versao do CUDA incompativel
    echo - Erros de sintaxe no codigo fonte
    echo.
    exit /b 1
)

echo.
echo ======================================================================
echo [OK] Compilacao concluida com sucesso!
echo ======================================================================
echo.

REM Verificar se executável foi criado
if not exist "%EXE_NAME%" (
    echo [ERRO] Executavel nao foi criado!
    exit /b 1
)

REM ============================================================================
REM EXECUÇÃO DOS TESTES
REM ============================================================================

echo ======================================================================
echo [RUN] Executando testes...
echo ======================================================================
echo.

REM Adicionar CUDA bin ao PATH para runtime
set "PATH=%CUDA_PATH%\bin;%PATH%"

REM Executar testes
"%EXE_NAME%"

set "TEST_RESULT=%ERRORLEVEL%"

echo.

REM ============================================================================
REM RESULTADO FINAL
REM ============================================================================

echo ======================================================================
if %TEST_RESULT% equ 0 (
    echo [SUCESSO] Todos os testes passaram!
) else (
    echo [FALHA] Alguns testes falharam!
)
echo ======================================================================
echo.

exit /b %TEST_RESULT%
