@echo off
REM ============================================================================
REM Build Script para precompute_freqs_cis CUDA
REM ============================================================================
REM Arquitetura: sm_61 (Pascal - GTX 10xx)
REM CUDA: 12.9
REM ============================================================================

setlocal enabledelayedexpansion

REM Configurações
set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9
set CL_PATH=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC

REM Verificar se CUDA path existe
if not exist "%CUDA_PATH%" (
    echo Erro: CUDA Toolkit não encontrado em %CUDA_PATH%
    echo Por favor, instale o CUDA Toolkit 12.9 ou atualize o script
    exit /b 1
)

REM Adicionar CUDA ao PATH
set PATH=%CUDA_PATH%\bin;%PATH%

REM Diretórios
set SCRIPT_DIR=%~dp0
set SRC_DIR=%SCRIPT_DIR%
set BUILD_DIR=%SCRIPT_DIR%build

REM Criar diretório de build
if not exist "%BUILD_DIR%" mkdir "%BUILD_DIR%"

REM Verificar se nvcc está disponível
where nvcc >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo Erro: nvcc não encontrado no PATH
    echo Verifique se o CUDA Toolkit está instalado corretamente
    exit /b 1
)

echo ============================================================================
echo Build: precompute_freqs_cis CUDA
echo Arquitetura: sm_61 (Pascal)
echo CUDA: 12.9
echo ============================================================================

REM Detectar arquitetura
nvcc --version >nul 2>&1
if %ERRORLEVEL% equ 0 (
    echo CUDA Version:
    nvcc --version | findstr /C:"release"
)

REM Opções de compilação
set NVCC_OPTS=-O3 -arch=sm_61 -std=c++17 -Xcompiler "/O2 /GL"
set NVCC_OPTS=%NVCC_OPTS% -use_fast_math -ftz=true -prec-div=false -prec-sqrt=false
set NVCC_OPTS=%NVCC_OPTS% --ptxas-options=-v -Xptxas -v

REM Compilar DLL
echo.
echo Compilando libfreqs_cis.dll...
echo.

nvcc %NVCC_OPTS% ^
    -D_WIN32 ^
    -DFREQS_CIS_EXPORTS ^
    -shared ^
    -o "%BUILD_DIR%\libfreqs_cis.dll" ^
    -I"%CUDA_PATH%\include" ^
    "%SRC_DIR%\precompute_freqs_cis.cu" ^
    -L"%CUDA_PATH%\lib\x64" -lcudart ^
    -Xlinker "/EXPORT:freqs_cis_precompute" ^
    -Xlinker "/EXPORT:freqs_cis_precompute_cached" ^
    -Xlinker "/EXPORT:freqs_cis_free_cache" ^
    -Xlinker "/EXPORT:freqs_cis_init_cache" ^
    -Xlinker "/EXPORT:freqs_cis_launch_kernel" ^
    -Xlinker "/EXPORT:freqs_cis_validate_params" ^
    -Xlinker "/EXPORT:freqs_cis_get_memory_size" ^
    -Xlinker "/EXPORT:freqs_cis_get_error_string"

if %ERRORLEVEL% neq 0 (
    echo.
    echo Erro na compilação!
    exit /b 1
)

REM Verificar se DLL foi criada
if exist "%BUILD_DIR%\libfreqs_cis.dll" (
    echo.
    echo ============================================================================
    echo Build concluído com sucesso!
    echo ============================================================================
    echo DLL: %BUILD_DIR%\libfreqs_cis.dll
    dir /B "%BUILD_DIR%\libfreqs_cis.dll"
    echo.
    
    REM Copiar DLL para diretório de plugins
    copy /Y "%BUILD_DIR%\libfreqs_cis.dll" "%SRC_DIR%" >nul
    echo DLL copiada para %SRC_DIR%
    
    REM Listar exports da DLL
    echo.
    echo Exports da DLL:
    dumpbin /exports "%BUILD_DIR%\libfreqs_cis.dll" | findstr "freqs_cis"
) else (
    echo.
    echo Erro: DLL não foi criada!
    exit /b 1
)

echo.
echo ============================================================================
echo Fim do build
echo ============================================================================

endlocal
exit /b 0
