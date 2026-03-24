@echo off
REM ============================================================================
REM Compile libtensor_ops.dll with explicit exports
REM Toolchain: Clang/LLVM for Windows (MSYS2)
REM Target: AVX2 + FMA + OpenMP for CPU optimization
REM ============================================================================

setlocal enabledelayedexpansion
set "SRC_DIR=%~dp0"
set "OUTPUT_DLL=%SRC_DIR%libtensor_ops.dll"
set "DEF_FILE=%SRC_DIR%libtensor_ops.def"

echo ============================================================================
echo [BUILD] libtensor_ops.dll - Native CPU Tensor Operations
echo ============================================================================
echo.

REM Check for required files
if not exist tensor_ops.c (
    echo [ERROR] tensor_ops.c not found!
    exit /b 1
)

if not exist safetensors_loader.c (
    echo [ERROR] safetensors_loader.c not found!
    exit /b 1
)

if not exist image_ops.c (
    echo [ERROR] image_ops.c not found!
    exit /b 1
)

if not exist libtensor_ops.def (
    echo [ERROR] libtensor_ops.def not found!
    exit /b 1
)

REM Check for clang
where clang >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] clang not found in PATH!
    echo Please install MSYS2 with clang or add it to PATH.
    exit /b 1
)

echo [INFO] Using clang: 
where clang
echo.

REM Optional: Check for AVX2 optimized version
set "AVX2_SOURCE="
if exist tensor_ops_avx2.c (
    REM Note: tensor_ops_avx2.c requires intrinsics not available in clang
    REM Skip AVX2 compilation for now
    echo [INFO] AVX2 source found but skipped (requires GCC intrinsics)
)

echo.
echo [1/4] Compiling tensor_ops.c with AVX2+FMA...
clang -c -O3 -mavx2 -mfma -mf16c -mavx -msse4.2 ^
    -funroll-loops -ffast-math ^
    -D_WIN32 -DEXPORT=""__declspec(dllexport)"" ^
    -I../../common ^
    -o tensor_ops.o ^
    tensor_ops.c

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Failed to compile tensor_ops.c
    exit /b 1
)
echo [OK] tensor_ops.o compiled

echo.
echo [2/4] Compiling safetensors_loader.c...
clang -c -O3 -mavx2 -mfma ^
    -funroll-loops ^
    -D_WIN32 -DEXPORT=""__declspec(dllexport)"" ^
    -I../../common ^
    -o safetensors_loader.o ^
    safetensors_loader.c

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Failed to compile safetensors_loader.c
    exit /b 1
)
echo [OK] safetensors_loader.o compiled

echo.
echo [3/4] Compiling image_ops.c...
clang -c -O3 ^
    -D_WIN32 -DEXPORT=""__declspec(dllexport)"" ^
    -I../../common ^
    -o image_ops.o ^
    image_ops.c

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Failed to compile image_ops.c
    exit /b 1
)
echo [OK] image_ops.o compiled

echo.
echo [4/4] Linking with .def file for explicit exports...
clang -shared -o "%OUTPUT_DLL%" ^
    tensor_ops.o safetensors_loader.o image_ops.o ^
    libtensor_ops.def ^
    -static-libgcc -lmsvcrt -lkernel32 -luser32 -lgdi32

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Failed to link libtensor_ops.dll
    exit /b 1
)

REM Cleanup object files
echo.
echo [CLEAN] Removing object files...
del *.o 2>nul

REM Display build results
echo.
echo ============================================================================
echo [SUCCESS] libtensor_ops.dll compiled successfully!
echo ============================================================================
echo.

REM Get DLL size
for %%A in ("%OUTPUT_DLL%") do set "DLL_SIZE=%%~zA"
echo [INFO] DLL Size: %DLL_SIZE% bytes

REM Count exports from .def file
set "TOTAL_EXPORTS=0"
for /f "tokens=*" %%i in ('findstr /R "^    [a-zA-Z]" "%DEF_FILE%" ^| find /C /V ""') do set "TOTAL_EXPORTS=%%i"
echo [INFO] Total Exports: %TOTAL_EXPORTS% functions

echo.
echo [VERIFY] Checking critical exports...
echo.

REM Verify critical exports
set "VERIFY_OK=1"

call :verify_export "tensor_linear"
call :verify_export "tensor_matmul"
call :verify_export "tensor_gelu"
call :verify_export "tensor_silu"
call :verify_export "tensor_rms_norm"
call :verify_export "tensor_softmax"
call :verify_export "create_tensor"
call :verify_export "open_safetensors"

echo.
if %VERIFY_OK% EQU 1 (
    echo ============================================================================
    echo [ALL CHECKS PASSED] All critical functions exported successfully!
    echo ============================================================================
) else (
    echo ============================================================================
    echo [ERROR] Some critical functions are missing from exports!
    echo ============================================================================
    exit /b 1
)

echo.
echo [INFO] Full export list:
dumpbin /exports "%OUTPUT_DLL%" | findstr "tensor_"
echo.

REM Copy to parent directory
echo [COPY] Copying DLL to parent directory...
copy "%OUTPUT_DLL%" "%SRC_DIR%..\libtensor_ops.dll" /Y >nul
if %ERRORLEVEL% EQU 0 (
    echo [OK] DLL copied para ..\libtensor_ops.dll
) else (
    echo [WARNING] Failed to copy DLL
)

echo.
echo [BUILD COMPLETE]
echo.

endlocal
exit /b 0

:verify_export
REM Function to verify if a symbol is exported
dumpbin /exports "%OUTPUT_DLL%" | findstr "%~1" >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo [OK] %~1 exported
) else (
    echo [ERROR] %~1 NOT found in exports!
    set "VERIFY_OK=0"
)
goto :eof
