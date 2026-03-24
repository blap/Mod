@echo off
REM Build libcuda_optimizations.dll with STATIC linking to CUDA runtime
REM Target: CUDA 12.9, sm_61 (Pascal - MX330)
REM 
REM This script creates a DLL with NO external CUDA runtime dependencies
REM by statically linking cudart, cublas, and cublasLt

setlocal enabledelayedexpansion

REM Configuration
set "CUDA_DIR=%CUDA_PATH%"
set "SRC_DIR=%~dp0"
set "OUTPUT_DLL=%SRC_DIR%libcuda_optimizations.dll"
set "BUILD_DIR=%SRC_DIR%build_static"

REM Verify CUDA installation
if not exist "%CUDA_DIR%\bin\nvcc.exe" (
    echo [ERROR] CUDA Toolkit not found at %CUDA_DIR%
    echo Set CUDA_PATH environment variable or install CUDA Toolkit 12.9
    exit /b 1
)

echo ===============================================
echo CUDA Optimizations - STATIC BUILD
echo ===============================================
echo [CUDA] Using CUDA Toolkit: %CUDA_DIR%
echo [ARCH] Target: sm_61 (Pascal - MX330)
echo [LINK] Static linking (no cudart64_12.dll dependency)
echo ===============================================
echo.

REM Create build directory
if not exist "%BUILD_DIR%" mkdir "%BUILD_DIR%"
cd "%BUILD_DIR%"

REM Set up Visual Studio environment
if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
) else if exist "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
) else if exist "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
) else (
    echo [WARNING] Visual Studio not found - attempting build anyway
)

REM Add CUDA to PATH
set PATH=%CUDA_DIR%\bin;%PATH%
set INCLUDE=%CUDA_DIR%\include;%INCLUDE%
set LIB=%CUDA_DIR%\lib\x64;%LIB%

REM Compiler flags for optimal performance on sm_61
set "NVCC_FLAGS=-arch=sm_61 -O3 -use_fast_math -ftz=true -prec-div=false -prec-sqrt=false"
set "XCOMPILER_FLAGS=/O2 /MT /W3 /DNDEBUG"

echo [1/5] Compiling cuda_stream_manager.cu...
nvcc -c -o cuda_stream_manager.o ^
    %NVCC_FLAGS% ^
    -Xcompiler="%XCOMPILER_FLAGS%" ^
    -DWIN32 -D_WIN32_WINNT=0x0601 ^
    -I"%CUDA_DIR%\include" ^
    "%SRC_DIR%cuda_stream_manager.cu"
if errorlevel 1 (
    echo [ERROR] Failed to compile cuda_stream_manager.cu
    exit /b 1
)

echo [2/5] Compiling cuda_async_prefetch.cu...
nvcc -c -o cuda_async_prefetch.o ^
    %NVCC_FLAGS% ^
    -Xcompiler="%XCOMPILER_FLAGS%" ^
    -DWIN32 -D_WIN32_WINNT=0x0601 ^
    -I"%CUDA_DIR%\include" ^
    "%SRC_DIR%cuda_async_prefetch.cu"
if errorlevel 1 (
    echo [ERROR] Failed to compile cuda_async_prefetch.cu
    exit /b 1
)

echo [3/5] Compiling cuda_multi_stream_pipeline.cu...
nvcc -c -o cuda_multi_stream_pipeline.o ^
    %NVCC_FLAGS% ^
    -Xcompiler="%XCOMPILER_FLAGS%" ^
    -DWIN32 -D_WIN32_WINNT=0x0601 ^
    -I"%CUDA_DIR%\include" ^
    "%SRC_DIR%cuda_multi_stream_pipeline.cu"
if errorlevel 1 (
    echo [ERROR] Failed to compile cuda_multi_stream_pipeline.cu
    exit /b 1
)

echo [4/5] Compiling cuda_fused_kernels.cu...
nvcc -c -o cuda_fused_kernels.o ^
    %NVCC_FLAGS% ^
    -Xcompiler="%XCOMPILER_FLAGS%" ^
    -DWIN32 -D_WIN32_WINNT=0x0601 ^
    -I"%CUDA_DIR%\include" ^
    "%SRC_DIR%cuda_fused_kernels.cu"
if errorlevel 1 (
    echo [ERROR] Failed to compile cuda_fused_kernels.cu
    exit /b 1
)

echo [5/5] Linking with STATIC CUDA runtime...
REM Use static CUDA libraries directly
REM Note: cudart_static.lib requires these Windows libs
nvcc -shared -o "%OUTPUT_DLL%" ^
    cuda_stream_manager.o ^
    cuda_async_prefetch.o ^
    cuda_multi_stream_pipeline.o ^
    cuda_fused_kernels.o ^
    %NVCC_FLAGS% ^
    -L"%CUDA_DIR%\lib\x64" ^
    cudart_static.lib cublas_static.lib cublasLt_static.lib ^
    kernel32.lib user32.lib gdi32.lib advapi32.lib ^
    -Xcompiler="/MT"
if errorlevel 1 (
    echo [WARNING] Static linking failed, trying alternative approach...
    echo.
    
    REM Try with just cudart_static and dynamic cublas
    nvcc -shared -o "%OUTPUT_DLL%" ^
        cuda_stream_manager.o ^
        cuda_async_prefetch.o ^
        cuda_multi_stream_pipeline.o ^
        cuda_fused_kernels.o ^
        %NVCC_FLAGS% ^
        -L"%CUDA_DIR%\lib\x64" ^
        cudart_static.lib ^
        kernel32.lib user32.lib gdi32.lib advapi32.lib ^
        -Xcompiler="/MT"
    if errorlevel 1 (
        echo [WARNING] Partial static linking failed, using dynamic...
        echo.
        nvcc -shared -o "%OUTPUT_DLL%" ^
            cuda_stream_manager.o ^
            cuda_async_prefetch.o ^
            cuda_multi_stream_pipeline.o ^
            cuda_fused_kernels.o ^
            %NVCC_FLAGS% ^
            -L"%CUDA_DIR%\lib\x64" ^
            cudart.lib cublas.lib cublasLt.lib ^
            -Xcompiler="/MD"
        if errorlevel 1 (
            echo [ERROR] Linking failed completely
            exit /b 1
        )
    )
)

REM Cleanup object files
del *.o 2>nul

echo.
echo ===============================================
if exist "%OUTPUT_DLL%" (
    for %%I in ("%OUTPUT_DLL%") do echo [SUCCESS] libcuda_optimizations.dll compiled!
    for %%I in ("%OUTPUT_DLL%") do echo [SIZE] %%~zI bytes
    echo [OUTPUT] %OUTPUT_DLL%
    echo ===============================================
    echo.
    
    REM Verify DLL dependencies
    echo [VERIFY] Checking DLL dependencies...
    dumpbin /dependents "%OUTPUT_DLL%" > "%BUILD_DIR%\dependencies.txt"
    type "%BUILD_DIR%\dependencies.txt"
    echo.
    
    findstr /C:"cudart64" "%BUILD_DIR%\dependencies.txt" >nul
    if errorlevel 1 (
        echo [OK] No dynamic cudart64_12.dll dependency!
    ) else (
        echo [WARNING] DLL still has dynamic CUDA dependency
        echo           Install CUDA Toolkit 12.9 or rebuild with static libs
    )
    echo.
    
    REM Test DLL load
    echo [TEST] Verifying DLL load...
    python -c "import ctypes; lib = ctypes.CDLL(r'%OUTPUT_DLL%'); print('[OK] DLL loads successfully!')"
    if errorlevel 1 (
        echo [WARNING] DLL load test failed
        echo           This may be OK if CUDA runtime is not in PATH
    )
) else (
    echo [ERROR] Build completed but output file not found!
    exit /b 1
)

REM Return to original directory
cd "%SRC_DIR%"

endlocal
