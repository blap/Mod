@echo off
REM ============================================================================
REM Build DLLs for Qwen3 VL 2B Model - CUDA sm_61 (GTX 10xx, MX330)
REM ============================================================================
REM Requires: CUDA 12.x, Visual Studio 2022 BuildTools
REM Target:   sm_61 (Compute Capability 6.1)
REM ============================================================================

setlocal enabledelayedexpansion

REM Configuration
set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9
set VS_PATH=C:\Program Files\Microsoft Visual Studio\2022\Community
set PROJECT_ROOT=C:\Users\Admin\Documents\GitHub\Mod
set CUDA_PLUGIN_DIR=%PROJECT_ROOT%\src\inference_pio\plugins\cuda
set NATIVE_SRC_DIR=%CUDA_PLUGIN_DIR%\native_src
set OUTPUT_DIR=%CUDA_PLUGIN_DIR%
set BUILD_DIR=%NATIVE_SRC_DIR%\build

REM Architecture for MX330 (sm_61)
set CUDA_ARCH=sm_61

echo ============================================================================
echo Build DLLs for Qwen3 VL 2B - CUDA sm_61
echo ============================================================================
echo CUDA Path:    %CUDA_PATH%
echo VS Path:      %VS_PATH%
echo Source Dir:   %NATIVE_SRC_DIR%
echo Output Dir:   %OUTPUT_DIR%
echo Architecture: %CUDA_ARCH%
echo ============================================================================
echo.

REM Check CUDA installation
if not exist "%CUDA_PATH%\bin\nvcc.exe" (
    echo ERROR: CUDA not found at %CUDA_PATH%
    echo Please install CUDA 12.x or update CUDA_PATH
    exit /b 1
)

REM Setup Visual Studio environment
echo Setting up Visual Studio environment...
if exist "%VS_PATH%\VC\Auxiliary\Build\vcvars64.bat" (
    call "%VS_PATH%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
) else (
    echo WARNING: Visual Studio not found at expected path
    echo Build may fail if cl.exe is not in PATH
)

REM Create build directory
if not exist "%BUILD_DIR%" mkdir "%BUILD_DIR%"
cd /d "%BUILD_DIR%"

REM Add CUDA to PATH
set PATH=%CUDA_PATH%\bin;%PATH%

REM Compiler flags for sm_61
set NVCC_FLAGS=-O3 -use_fast_math -std=c++17
set CL_FLAGS=/O2 /MD /DNDEBUG

echo.
echo ============================================================================
echo [1/5] Building libtensor_ops.dll (tensor operations)
echo ============================================================================
nvcc -shared -o "%OUTPUT_DIR%\libtensor_ops.dll" ^
    -arch=%CUDA_ARCH% ^
    %NVCC_FLAGS% ^
    -Xcompiler="%CL_FLAGS%" ^
    -DWIN32 -D_WIN32_WINNT=0x0601 ^
    -lcudart -L"%CUDA_PATH%\lib\x64" ^
    "%NATIVE_SRC_DIR%\tensor_ops_cuda.cu"
if errorlevel 1 (
    echo ERROR: Failed to build libtensor_ops.dll
    goto :error
)
echo [OK] libtensor_ops.dll created
echo.

echo ============================================================================
echo [2/5] Building libcuda_optimizations.dll (cuda kernels)
echo ============================================================================
nvcc -shared -o "%OUTPUT_DIR%\libcuda_optimizations.dll" ^
    -arch=%CUDA_ARCH% ^
    %NVCC_FLAGS% ^
    -Xcompiler="%CL_FLAGS%" ^
    -DWIN32 -D_WIN32_WINNT=0x0601 ^
    -lcudart -L"%CUDA_PATH%\lib\x64" ^
    "%NATIVE_SRC_DIR%\cuda_stream_manager.cu" ^
    "%NATIVE_SRC_DIR%\cuda_async_prefetch.cu" ^
    "%NATIVE_SRC_DIR%\cuda_multi_stream_pipeline.cu" ^
    "%NATIVE_SRC_DIR%\cuda_fused_kernels.cu"
if errorlevel 1 (
    echo ERROR: Failed to build libcuda_optimizations.dll
    goto :error
)
echo [OK] libcuda_optimizations.dll created
echo.

echo ============================================================================
echo [3/5] Building cuda_kernels.dll (MLP operations)
echo ============================================================================
nvcc -shared -o "%OUTPUT_DIR%\cuda_kernels.dll" ^
    -arch=%CUDA_ARCH% ^
    %NVCC_FLAGS% ^
    -Xcompiler="%CL_FLAGS%" ^
    -DWIN32 -D_WIN32_WINNT=0x0601 ^
    -lcudart -L"%CUDA_PATH%\lib\x64" ^
    "%CUDA_PLUGIN_DIR%\cuda_kernels.cu"
if errorlevel 1 (
    echo ERROR: Failed to build cuda_kernels.dll
    goto :error
)
echo [OK] cuda_kernels.dll created
echo.

echo ============================================================================
echo [4/5] Building cuda_matmul.dll (matrix multiplication - tiled_matmul_custom)
echo ============================================================================
nvcc -shared -o "%OUTPUT_DIR%\cuda_matmul.dll" ^
    -arch=%CUDA_ARCH% ^
    %NVCC_FLAGS% ^
    -Xcompiler="%CL_FLAGS%" ^
    -DWIN32 -D_WIN32_WINNT=0x0601 ^
    -lcudart -L"%CUDA_PATH%\lib\x64" ^
    "%CUDA_PLUGIN_DIR%\tiled_matmul_custom.cu"
if errorlevel 1 (
    echo ERROR: Failed to build cuda_matmul.dll
    goto :error
)
echo [OK] cuda_matmul.dll created
echo.

echo ============================================================================
echo [5/5] Building cuda_norm.dll (normalization - normalization_custom)
echo ============================================================================
nvcc -shared -o "%OUTPUT_DIR%\cuda_norm.dll" ^
    -arch=%CUDA_ARCH% ^
    %NVCC_FLAGS% ^
    -Xcompiler="%CL_FLAGS%" ^
    -DWIN32 -D_WIN32_WINNT=0x0601 ^
    -lcudart -L"%CUDA_PATH%\lib\x64" ^
    "%CUDA_PLUGIN_DIR%\normalization_custom.cu"
if errorlevel 1 (
    echo ERROR: Failed to build cuda_norm.dll
    goto :error
)
echo [OK] cuda_norm.dll created
echo.

echo ============================================================================
echo Build completed successfully!
echo ============================================================================
echo.
echo Generated DLLs:
dir /B "%OUTPUT_DIR%\*.dll" | findstr /C:"tensor_ops" /C:"cuda_optimizations" /C:"cuda_kernels" /C:"cuda_matmul" /C:"cuda_norm"
echo.
echo Output directory: %OUTPUT_DIR%
echo.

REM Validate DLLs
echo ============================================================================
echo Validating DLLs...
echo ============================================================================
echo.

set DLL_COUNT=0
if exist "%OUTPUT_DIR%\libtensor_ops.dll" set /a DLL_COUNT+=1
if exist "%OUTPUT_DIR%\libcuda_optimizations.dll" set /a DLL_COUNT+=1
if exist "%OUTPUT_DIR%\cuda_kernels.dll" set /a DLL_COUNT+=1
if exist "%OUTPUT_DIR%\cuda_matmul.dll" set /a DLL_COUNT+=1
if exist "%OUTPUT_DIR%\cuda_norm.dll" set /a DLL_COUNT+=1

echo DLLs generated: %DLL_COUNT%/5
echo.

if %DLL_COUNT%==5 (
    echo [SUCCESS] All DLLs built successfully!
) else (
    echo [WARNING] Some DLLs may be missing
)

echo.
goto :end

:error
echo.
echo ============================================================================
echo BUILD FAILED!
echo ============================================================================
echo.
exit /b 1

:end
endlocal
exit /b 0
