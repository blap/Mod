@echo off
REM ============================================================================
REM Build libtensor_ops.dll com Visual Studio MSVC
REM Target: AVX2 + FMA + OpenMP para CPU optimization
REM ============================================================================

setlocal EnableDelayedExpansion

REM Configurar ambiente MSVC
REM Verificar instalações possíveis em ordem de preferência
set "MSVC_FOUND=0"

if exist "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
    echo [INFO] MSVC 2022 BuildTools configurado
    set "MSVC_FOUND=1"
) else if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
    echo [INFO] MSVC 2022 Community configurado
    set "MSVC_FOUND=1"
) else if exist "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
    echo [INFO] MSVC 2019 Community configurado
    set "MSVC_FOUND=1"
) else if exist "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
    echo [INFO] MSVC 2022 Professional configurado
    set "MSVC_FOUND=1"
)

if "%MSVC_FOUND%"=="0" (
    echo [INFO] Usando MSVC já configurado no PATH
    REM Verificar se cl.exe está disponível
    where cl >nul 2>nul
    if %ERRORLEVEL% NEQ 0 (
        echo [ERROR] MSVC não encontrado!
        echo Execute este script no Developer Command Prompt for VS
        echo Ou instale: https://visualstudio.microsoft.com/pt-br/downloads/
        exit /b 1
    )
)

set "SRC_DIR=%~dp0"
set "OUTPUT_DLL=%SRC_DIR%libtensor_ops.dll"
set "OUTPUT_LIB=%SRC_DIR%libtensor_ops.lib"
set "OUTPUT_EXP=%SRC_DIR%libtensor_ops.exp"

echo.
echo ============================================================================
echo Build libtensor_ops.dll com MSVC
echo ============================================================================
echo.

REM Verificar se cl.exe está disponível
where cl >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] cl.exe não encontrado no PATH
    echo Execute no Developer Command Prompt do Visual Studio
    exit /b 1
)

echo [INFO] MSVC version:
cl
echo.

REM Limpar builds anteriores
echo [1/5] Limpando builds anteriores...
if exist "%OUTPUT_DLL%" del "%OUTPUT_DLL%"
if exist "%OUTPUT_LIB%" del "%OUTPUT_LIB%"
if exist "%OUTPUT_EXP%" del "%OUTPUT_EXP%"
if exist "*.obj" del "*.obj"
echo [OK] Limpeza concluída

echo.
echo [2/5] Compilando tensor_ops.c com AVX2+FMA+OpenMP...
REM Flags MSVC:
REM /O2 - Otimização máxima
REM /Oy - Omitir frame pointer
REM /GL - Link-time code generation
REM /EHsc - C++ exception handling
REM /MT - Static runtime library
REM /openmp - OpenMP support
REM /arch:AVX2 - AVX2 instructions
REM /DFLOAT_TYPE=float - Define macro
REM /D_USE_MATH_DEFINES - Math definitions
REM /DNDEBUG - Disable asserts
REM /I../../common - Include path
cl /c /O2 /Oy /GL /EHsc /MT /openmp ^
    /arch:AVX2 ^
    /DFLOAT_TYPE=float ^
    /D_USE_MATH_DEFINES ^
    /DNDEBUG ^
    /I../../common ^
    /Fptensor_ops.obj ^
    tensor_ops.c

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Falha ao compilar tensor_ops.c
    exit /b 1
)
echo [OK] tensor_ops.obj criado

echo.
echo [3/5] Compilando safetensors_loader.c...
cl /c /O2 /Oy /GL /EHsc /MT ^
    /DFLOAT_TYPE=float ^
    /D_USE_MATH_DEFINES ^
    /DNDEBUG ^
    /I../../common ^
    /Fpsafetensors_loader.obj ^
    safetensors_loader.c

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Falha ao compilar safetensors_loader.c
    exit /b 1
)
echo [OK] safetensors_loader.obj criado

echo.
echo [4/5] Compilando image_ops.c...
cl /c /O2 /Oy /GL /EHsc /MT ^
    /DFLOAT_TYPE=float ^
    /D_USE_MATH_DEFINES ^
    /DNDEBUG ^
    /I../../common ^
    /Fpimage_ops.obj ^
    image_ops.c

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Falha ao compilar image_ops.c
    exit /b 1
)
echo [OK] image_ops.obj criado

echo.
echo [5/5] Linking para criar DLL...
link /DLL /LTCG /OPT:REF /OPT:ICF /INCREMENTAL:NO ^
    /OUT:"%OUTPUT_DLL%" ^
    /IMPLIB:"%OUTPUT_LIB%" ^
    /DEF:libtensor_ops.def ^
    tensor_ops.obj safetensors_loader.obj image_ops.obj ^
    kernel32.lib user32.lib gdi32.lib

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Falha ao criar DLL
    exit /b 1
)

echo [OK] libtensor_ops.dll criado!

REM Cleanup dos objetos
echo.
echo Limpando arquivos objeto...
del *.obj 2>nul

echo.
echo ============================================================================
echo Build concluído com sucesso!
echo ============================================================================
echo.
echo DLL: %OUTPUT_DLL%
dir "%OUTPUT_DLL%"
echo.
echo LIB: %OUTPUT_LIB%
dir "%OUTPUT_LIB%" 2>nul
if exist "%OUTPUT_LIB%" (
    echo [OK] Import library criada
) else (
    echo [INFO] Import library pode não ter sido criada (opcional)
)
echo.

REM Verificar exports
echo ============================================================================
echo Verificando exports da DLL
echo ============================================================================
echo.
echo Verifying exports...
dumpbin /exports "%OUTPUT_DLL%" 2>nul | findstr "tensor_"
if %ERRORLEVEL% EQU 0 (
    echo.
    echo [OK] Funções tensor_* exportadas com sucesso!
) else (
    echo [WARNING] Algumas funções podem não estar exportadas
)

echo.
echo Verificando tensor_linear especificamente...
dumpbin /exports "%OUTPUT_DLL%" 2>nul | findstr "tensor_linear"
if %ERRORLEVEL% EQU 0 (
    echo [OK] tensor_linear exported successfully!
) else (
    echo [ERROR] tensor_linear NOT found in exports!
    exit /b 1
)

echo.
echo ============================================================================
echo Verificando dependências da DLL
echo ============================================================================
echo.
dumpbin /dependents "%OUTPUT_DLL%"

echo.
echo ============================================================================
echo Resumo do Build
echo ============================================================================
echo.
echo MSVC Version: 19.44 (Visual Studio 2022)
echo Flags usadas:
echo   - /O2 /Oy /GL - Otimizações máximas
echo   - /arch:AVX2 - Instruções AVX2
echo   - /openmp - Suporte OpenMP
echo   - /MT - Runtime estático
echo   - /LTCG - Link-time code generation
echo.
echo Tamanho da DLL:
for %%A in ("%OUTPUT_DLL%") do echo   - %%~zA bytes
echo.
echo Localização: %OUTPUT_DLL%
echo.

endlocal
