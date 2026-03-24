@echo off
REM =============================================================================
REM MSVC Build Script for libtensor_ops.dll with Static Linking
REM =============================================================================
REM Flags:
REM   /MT = Static linking with CRT (no external MSVC*.DLL dependencies)
REM   /LD = Create DLL
REM   /O2 = Maximum optimization
REM   /arch:AVX2 = Optimize for AVX2
REM   /I = Include path for headers
REM =============================================================================

echo =============================================================================
echo Building libtensor_ops.dll with MSVC (Static Linking)
echo =============================================================================

REM Set include path for common headers
set INCLUDE_PATH=../../common

REM Create output directory if not exists
if not exist ..\Release mkdir ..\Release

echo [1/3] Compiling tensor_ops.c with static CRT...
cl /c /O2 /arch:AVX2 /MT /I"%INCLUDE_PATH%" /D_WIN32 /D_CRT_SECURE_NO_WARNINGS tensor_ops.c /Fetensor_ops.obj

if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Compilation failed!
    exit /b 1
)

echo [2/3] Compiling safetensors_loader.c...
cl /c /O2 /arch:AVX2 /MT /I"%INCLUDE_PATH%" /D_WIN32 /D_CRT_SECURE_NO_WARNINGS safetensors_loader.c /Fesafetensors_loader.obj

if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Compilation failed!
    exit /b 1
)

echo [3/3] Compiling image_ops.c...
cl /c /O2 /arch:AVX2 /MT /I"%INCLUDE_PATH%" /D_WIN32 /D_CRT_SECURE_NO_WARNINGS image_ops.c /Feimage_ops.obj

if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Compilation failed!
    exit /b 1
)

echo =============================================================================
echo Linking DLL with static runtime...
echo =============================================================================

cl /LD /O2 tensor_ops.obj safetensors_loader.obj image_ops.obj /Felibtensor_ops.dll /link /NODEFAULTLIB:msvcrt.lib

if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Linking failed!
    exit /b 1
)

REM Copy DLL to parent directory
copy libtensor_ops.dll ..\libtensor_ops.dll
copy libtensor_ops.dll ..\Release\libtensor_ops.dll

REM Copy import lib as well
if exist libtensor_ops.lib (
    copy libtensor_ops.lib ..\libtensor_ops.lib
    copy libtensor_ops.lib ..\Release\libtensor_ops.lib
)

if exist libtensor_ops.exp (
    copy libtensor_ops.exp ..\libtensor_ops.exp
    copy libtensor_ops.exp ..\Release\libtensor_ops.exp
)

echo =============================================================================
echo Build Successful!
echo Output: ..\libtensor_ops.dll
echo =============================================================================

REM Cleanup object files
del *.obj

exit /b 0
