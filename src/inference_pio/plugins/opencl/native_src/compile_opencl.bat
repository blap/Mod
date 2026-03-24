@echo off
REM =============================================================================
REM OPENCL KERNELS - WINDOWS COMPILE SCRIPT
REM =============================================================================
REM
REM Script para compilar kernels OpenCL para DLLs no Windows.
REM Requer:
REM   - OpenCL SDK instalado
REM   - Visual Studio com C++ build tools
REM   - Path do OpenCL configurado
REM
REM Uso: compile_opencl.bat [kernel_name]
REM
REM Autor: Custom Implementation
REM =============================================================================

setlocal EnableDelayedExpansion

REM Configurações
set OPENCL_DIR=C:\Program Files\NVIDIA GPU Computing Toolkit\OpenCL
set OPENCL_INCLUDE=%OPENCL_DIR%\include
set OPENCL_LIB=%OPENCL_DIR%\lib\x64

REM Diretórios do projeto
set SCRIPT_DIR=%~dp0
set BUILD_DIR=%SCRIPT_DIR%\build
set OUTPUT_DIR=%SCRIPT_DIR%

REM Criar diretório de build
if not exist "%BUILD_DIR%" mkdir "%BUILD_DIR%"

REM Verificar argumentos
if "%1"=="" (
    echo Compilando todos os kernels OpenCL...
    goto :compile_all
)

REM Compilar kernel específico
set KERNEL_NAME=%1
goto :compile_kernel

:compile_all
echo.
echo ================================================================
echo COMPILANDO TODOS OS KERNELS OPENCL
echo ================================================================
echo.

REM Lista de kernels para compilar
set KERNELS=cl_flash_attention cl_paged_attention cl_deltanet cl_bf16_conversion cl_tensor_core_fallback

for %%K in (%KERNELS%) do (
    call :compile_kernel %%K
)

goto :end

:compile_kernel
set KERNEL_NAME=%1
echo.
echo ---------------------------------------------------------------
echo Compilando %KERNEL_NAME%...
echo ---------------------------------------------------------------

REM Verificar se arquivo fonte existe
set SOURCE_FILE=%SCRIPT_DIR%%KERNEL_NAME%.c
if not exist "%SOURCE_FILE%" (
    echo ERRO: Arquivo fonte nao encontrado: %SOURCE_FILE%
    goto :error
)

REM Opções de compilação
set CL_FLAGS=/O2 /LD /I"%OPENCL_INCLUDE%" /Fe"%OUTPUT_DIR%%KERNEL_NAME%.dll"

REM Compilar com MSVC
echo Executando: cl.exe %CL_FLAGS% %SOURCE_FILE% /link /LIBPATH:"%OPENCL_LIB%" OpenCL.lib
cl.exe %CL_FLAGS% %SOURCE_FILE% /link /LIBPATH:"%OPENCL_LIB%" OpenCL.lib

if %ERRORLEVEL% neq 0 (
    echo ERRO: Falha ao compilar %KERNEL_NAME%
    goto :error
)

echo SUCESSO: %KERNEL_NAME%.dll compilado com sucesso
goto :success

:success
echo.
echo [OK] %KERNEL_NAME% compilado com sucesso
goto :eof

:error
echo [ERRO] Falha ao compilar %KERNEL_NAME%
exit /b 1

:end
echo.
echo ================================================================
echo COMPILACAO COMPLETA
echo ================================================================
echo.
echo DLLs compiladas em: %OUTPUT_DIR%
echo.

REM Listar DLLs compiladas
dir /b %OUTPUT_DIR%\*.dll 2>nul

endlocal
exit /b 0
