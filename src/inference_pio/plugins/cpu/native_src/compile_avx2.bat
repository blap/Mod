@echo off
REM Compile CPU backend with AVX2 optimizations for MSVC
REM Usage: compile_avx2.bat

setlocal

REM Set paths
set BASE_DIR=%~dp0
set OUTPUT_DLL=%BASE_DIR%libtensor_ops_avx2.dll
set OUTPUT_LIB=%BASE_DIR%libtensor_ops_avx2.lib

REM Find Visual Studio compiler
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" 2>nul
if errorlevel 1 (
    echo Visual Studio not found, trying alternative paths...
    call "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat" 2>nul
)

REM Check if cl.exe is available
where cl.exe >nul 2>nul
if errorlevel 1 (
    echo ERROR: cl.exe not found. Please install Visual Studio with C++ tools.
    exit /b 1
)

echo Compiling CPU backend with AVX2 optimizations...
echo Output: %OUTPUT_DLL%

REM Compile with AVX2 flag
cl.exe /O2 /arch:AVX2 /LD ^
    /I"%BASE_DIR%..\..\common" ^
    /Fe:%OUTPUT_DLL% ^
    %BASE_DIR%tensor_ops.c ^
    %BASE_DIR%safetensors_loader.c ^
    %BASE_DIR%image_ops.c ^
    %BASE_DIR%tensor_ops_avx2.c ^
    /link /OUT:%OUTPUT_DLL% ^
    kernel32.lib user32.lib gdi32.lib winspool.lib comdlg32.lib ^
    advapi32.lib shell32.lib ole32.lib oleaut32.lib uuid.lib odbc32.lib ^
    odbccp32.lib

if errorlevel 1 (
    echo Compilation failed!
    exit /b 1
)

echo.
echo Compilation successful!
echo AVX2 optimized backend: %OUTPUT_DLL%

REM Test CPU features
echo.
echo CPU Features:
python -c "import cpuinfo; info = cpuinfo.get_cpu_info(); print('  AVX2:', 'avx2' in info.get('flags', [])); print('  AVX512:', any('avx512' in f for f in info.get('flags', [])))" 2>nul || echo "  (py-cpuinfo not installed)"

endlocal
