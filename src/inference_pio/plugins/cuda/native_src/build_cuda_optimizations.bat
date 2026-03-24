@echo off
REM Build script for CUDA Optimizations on Windows
REM Requires: CUDA Toolkit, Visual Studio with C++ support
REM
REM Usage: build_cuda_optimizations.bat [Release^|Debug]

setlocal enabledelayedexpansion

REM Configuration
set BUILD_TYPE=%1
if "%BUILD_TYPE%"=="" set BUILD_TYPE=Release
set CUDA_PATH_DEFAULT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA
set OUTPUT_DIR=%~dp0..
set SOURCE_DIR=%~dp0

REM Find CUDA installation
if exist "%CUDA_PATH_DEFAULT%\bin\nvcc.exe" (
    set CUDA_PATH=%CUDA_PATH_DEFAULT%
) else (
    if defined CUDA_PATH (
        echo Using CUDA_PATH from environment: %CUDA_PATH%
    ) else (
        echo ERROR: CUDA not found. Please install CUDA or set CUDA_PATH environment variable.
        exit /b 1
    )
)

echo ===============================================
echo CUDA Optimizations Build Script
echo ===============================================
echo Build Type: %BUILD_TYPE%
echo CUDA Path: %CUDA_PATH%
echo Output Dir: %OUTPUT_DIR%
echo ===============================================

REM Set up Visual Studio environment
if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
) else if exist "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
) else if exist "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
) else if exist "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat"
) else (
    echo WARNING: Visual Studio not found. Build may fail.
)

REM Add CUDA to PATH
set PATH=%CUDA_PATH%\bin;%PATH%
set INCLUDE=%CUDA_PATH%\include;%INCLUDE%
set LIB=%CUDA_PATH%\lib\x64;%LIB%

REM Create build directory
set BUILD_DIR=%~dp0build
if not exist "%BUILD_DIR%" mkdir "%BUILD_DIR%"
cd "%BUILD_DIR%"

REM Source files
set SOURCES=^
    "%SOURCE_DIR%cuda_stream_manager.cu" ^
    "%SOURCE_DIR%cuda_async_prefetch.cu" ^
    "%SOURCE_DIR%cuda_multi_stream_pipeline.cu" ^
    "%SOURCE_DIR%cuda_fused_kernels.cu"

REM Compiler flags
set NVCC_FLAGS=-O3 -use_fast_math -std=c++17
set NVCC_FLAGS_DEBUG=-G -g -std=c++17

if "%BUILD_TYPE%"=="Debug" (
    set NVCC_FLAGS=%NVCC_FLAGS_DEBUG%
)

REM Detect GPU architecture
echo Detecting GPU architecture...
nvcc --list-gpu-arch 2>nul > arch_temp.txt
set /p GPU_ARCHS=<arch_temp.txt
del arch_temp.txt 2>nul

REM Set architecture based on detection or default
set CUDA_ARCH=sm_61
if "!GPU_ARCHS!"=="" (
    echo WARNING: Could not detect GPU architecture, using sm_61 as default
) else (
    echo Detected GPU architectures: !GPU_ARCHS!
    if "!GPU_ARCHS!"=="sm_86" set CUDA_ARCH=sm_86
    if "!GPU_ARCHS!"=="sm_75" set CUDA_ARCH=sm_75
    if "!GPU_ARCHS!"=="sm_70" set CUDA_ARCH=sm_70
    if "!GPU_ARCHS!"=="sm_61" set CUDA_ARCH=sm_61
    if "!GPU_ARCHS!"=="sm_60" set CUDA_ARCH=sm_60
)

echo Using CUDA architecture: %CUDA_ARCH%

REM Build command
echo Building CUDA optimizations library...
nvcc -shared -o "%OUTPUT_DIR%\libcuda_optimizations.dll" ^
    -arch=%CUDA_ARCH% ^
    %NVCC_FLAGS% ^
    -Xcompiler="/O2 /MD" ^
    -DWIN32 -D_WIN32_WINNT=0x0601 ^
    -lcudart -L"%CUDA_PATH%\lib\x64" ^
    %SOURCES%

if errorlevel 1 (
    echo ERROR: Build failed!
    cd "%~dp0"
    exit /b 1
)

REM Check if build succeeded
if exist "%OUTPUT_DIR%\libcuda_optimizations.dll" (
    echo ===============================================
    echo Build successful!
    echo Output: %OUTPUT_DIR%\libcuda_optimizations.dll
    echo ===============================================
    
    REM Copy DLL to common plugins directory
    if exist "%~dp0..\common" (
        copy /Y "%OUTPUT_DIR%\libcuda_optimizations.dll" "%~dp0..\common\" >nul
        echo Copied to common plugins directory
    )
) else (
    echo ERROR: Build completed but output file not found!
    cd "%~dp0"
    exit /b 1
)

REM Cleanup
cd "%~dp0"
endlocal
