@echo off
REM =============================================================================
REM BUILD SCRIPT - TEST INTEGRATED KERNELS V1/V2/V3
REM =============================================================================
REM
REM Compila e executa os testes de integração para Flash Attention V1/V2/V3
REM com 20 otimizações.
REM
REM Usage:
REM   build_and_test_integrated.bat [debug|release]
REM
REM =============================================================================

setlocal enabledelayedexpansion

REM Configurações
set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9
set NVCC=nvcc
set BUILD_DIR=build
set TEST_DIR=tests\test_flash_attention_all_versions
set SOURCE_FILE=%TEST_DIR%\test_integrated_kernels.cu
set OUTPUT_EXE=%BUILD_DIR%\test_integrated.exe

REM Arquitetura alvo
set ARCH=sm_61

REM Verificar argumentos
set BUILD_TYPE=release
if "%1"=="debug" set BUILD_TYPE=debug
if "%1"=="Debug" set BUILD_TYPE=debug

echo =============================================================================
echo BUILD - TEST INTEGRATED KERNELS V1/V2/V3
echo =============================================================================
echo.
echo Build Type: %BUILD_TYPE%
echo Architecture: %ARCH%
echo Source: %SOURCE_FILE%
echo Output: %OUTPUT_EXE%
echo.

REM Verificar NVCC
where %NVCC% >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERRO] NVCC nao encontrado. Verifique instalacao do CUDA Toolkit.
    exit /b 1
)

echo [INFO] NVCC encontrado
echo.

REM Verificar DLLs integradas
echo Verificando DLLs integradas...
set DLLS_FOUND=0

if exist %BUILD_DIR%\flash_attention_v1_integrated.dll (
    echo   [OK] V1: flash_attention_v1_integrated.dll
    set /a DLLS_FOUND+=1
) else (
    echo   [ERRO] V1: flash_attention_v1_integrated.dll NAO encontrada
)

if exist %BUILD_DIR%\flash_attention_v2_integrated.dll (
    echo   [OK] V2: flash_attention_v2_integrated.dll
    set /a DLLS_FOUND+=1
) else (
    echo   [ERRO] V2: flash_attention_v2_integrated.dll NAO encontrada
)

if exist %BUILD_DIR%\flash_attention_v3_integrated.dll (
    echo   [OK] V3: flash_attention_v3_integrated.dll
    set /a DLLS_FOUND+=1
) else (
    echo   [ERRO] V3: flash_attention_v3_integrated.dll NAO encontrada
)

echo.
if %DLLS_FOUND% neq 3 (
    echo [ERRO] DLLs integradas nao encontradas. Execute build das DLLs primeiro.
    exit /b 1
)

echo Todas DLLs encontradas!
echo.

REM Criar diretorio de build
if not exist %BUILD_DIR% mkdir %BUILD_DIR%

REM Compilar
echo Compilando testes integrados...
echo.

set NVCC_FLAGS=-arch=%ARCH%
set NVCC_FLAGS=%NVCC_FLAGS% -O3
set NVCC_FLAGS=%NVCC_FLAGS% --use_fast_math
set NVCC_FLAGS=%NVCC_FLAGS% -I src/inference_pio/plugins/flash_attention
set NVCC_FLAGS=%NVCC_FLAGS% -rdc=true
set NVCC_FLAGS=%NVCC_FLAGS% -L %BUILD_DIR%
set NVCC_FLAGS=%NVCC_FLAGS% -lflash_attention_v1_integrated
set NVCC_FLAGS=%NVCC_FLAGS% -lflash_attention_v2_integrated
set NVCC_FLAGS=%NVCC_FLAGS% -lflash_attention_v3_integrated

if "%BUILD_TYPE%"=="debug" (
    set NVCC_FLAGS=%NVCC_FLAGS% -G -g
    echo [INFO] Build DEBUG com simbolos
) else (
    echo [INFO] Build RELEASE otimizado
)

echo Command: %NVCC% %NVCC_FLAGS% -o %OUTPUT_EXE% %SOURCE_FILE%
echo.

%NVCC% %NVCC_FLAGS% -o %OUTPUT_EXE% %SOURCE_FILE%

if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERRO] Compilacao falhou!
    exit /b 1
)

echo.
echo [OK] Compilacao concluida com sucesso!
echo.

REM Executar testes
echo =============================================================================
echo EXECUCAO - TEST INTEGRATED KERNELS
echo =============================================================================
echo.

cd %BUILD_DIR%
test_integrated.exe
set TEST_RESULT=%ERRORLEVEL%
cd ..

echo.
echo =============================================================================
echo BUILD & TEST COMPLETO
echo =============================================================================
echo.
echo Exit Code: %TEST_RESULT%
echo.

if %TEST_RESULT% equ 0 (
    echo ✅ TODOS OS TESTES PASSARAM!
    echo.
    echo Relatorio salvo em: %TEST_DIR%\TEST_INTEGRATED_REPORT.md
) else (
    echo ❌ ALGUNS TESTES FALHARAM!
    echo.
    echo Verifique o output acima para detalhes.
)

endlocal
exit /b %TEST_RESULT%
