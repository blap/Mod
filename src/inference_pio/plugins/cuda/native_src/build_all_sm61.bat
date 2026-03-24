@echo off
REM Build All CUDA DLLs for CUDA 12.9 sm_61
REM Compila todas as DLLs CUDA para arquitetura sm_61

echo ============================================================
echo Build CUDA DLLs - CUDA 12.9 sm_61
echo ============================================================
echo.

REM Verificar se nvcc esta disponivel
where nvcc >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo ERRO: nvcc nao encontrado no PATH
    echo Certifique-se que CUDA 12.9 esta instalado e no PATH
    exit /b 1
)

echo NVCC encontrado:
nvcc --version
echo.

cd /d "%~dp0"

REM Limpar DLLs antigas
echo Limpando DLLs antigas...
del /Q *.dll *.lib *.exp 2>nul
echo.

REM ============================================================
REM 1. CUDA Attention DLL
REM ============================================================
echo [1/8] Compilando cuda_attention.dll...
nvcc -arch=sm_61 -O3 -shared -o cuda_attention.dll cuda_attention.cu -lcudart
if %ERRORLEVEL% EQU 0 (
    echo   SUCCESS: cuda_attention.dll compilada
) else (
    echo   ERRO: Falha ao compilar cuda_attention.dll
)
echo.

REM ============================================================
REM 2. CUDA Kernels DLL (MLP)
REM ============================================================
echo [2/8] Compilando cuda_kernels.dll...
nvcc -arch=sm_61 -O3 -shared -o cuda_kernels.dll new_cuda_kernels.cu -lcudart
if %ERRORLEVEL% EQU 0 (
    echo   SUCCESS: cuda_kernels.dll compilada
) else (
    echo   ERRO: Falha ao compilar cuda_kernels.dll
)
echo.

REM ============================================================
REM 3. CUDA Softmax DLL
REM ============================================================
echo [3/8] Compilando cuda_softmax.dll...
nvcc -arch=sm_61 -O3 -shared -o cuda_softmax.dll cuda_softmax.cu -lcudart
if %ERRORLEVEL% EQU 0 (
    echo   SUCCESS: cuda_softmax.dll compilada
) else (
    echo   ERRO: Falha ao compilar cuda_softmax.dll
)
echo.

REM ============================================================
REM 4. CUDA Stream Manager DLL
REM ============================================================
echo [4/8] Compilando cuda_stream_manager.dll...
nvcc -arch=sm_61 -O3 -shared -o cuda_stream_manager.dll cuda_stream_manager.cu -lcudart
if %ERRORLEVEL% EQU 0 (
    echo   SUCCESS: cuda_stream_manager.dll compilada
) else (
    echo   ERRO: Falha ao compilar cuda_stream_manager.dll
)
echo.

REM ============================================================
REM 5. CUDA Multi-Stream Pipeline DLL
REM ============================================================
echo [5/8] Compilando cuda_multi_stream_pipeline.dll...
nvcc -arch=sm_61 -O3 -shared -o cuda_multi_stream_pipeline.dll cuda_multi_stream_pipeline.cu -lcudart
if %ERRORLEVEL% EQU 0 (
    echo   SUCCESS: cuda_multi_stream_pipeline.dll compilada
) else (
    echo   ERRO: Falha ao compilar cuda_multi_stream_pipeline.dll
)
echo.

REM ============================================================
REM 6. CUDA Async Prefetch DLL
REM ============================================================
echo [6/8] Compilando cuda_async_prefetch.dll...
nvcc -arch=sm_61 -O3 -shared -o cuda_async_prefetch.dll cuda_async_prefetch.cu -lcudart
if %ERRORLEVEL% EQU 0 (
    echo   SUCCESS: cuda_async_prefetch.dll compilada
) else (
    echo   ERRO: Falha ao compilar cuda_async_prefetch.dll
)
echo.

REM ============================================================
REM 7. Tensor Ops CUDA DLL
REM ============================================================
echo [7/8] Compilando tensor_ops_cuda.dll...
nvcc -arch=sm_61 -O3 -shared -o tensor_ops_cuda.dll tensor_ops_cuda.cu -lcudart
if %ERRORLEVEL% EQU 0 (
    echo   SUCCESS: tensor_ops_cuda.dll compilada
) else (
    echo   ERRO: Falha ao compilar tensor_ops_cuda.dll
)
echo.

REM ============================================================
REM 8. Flash Attention Unified DLL
REM ============================================================
echo [8/8] Compilando flash_attention_unified.dll...
nvcc -arch=sm_61 -O3 -shared -o flash_attention_unified.dll flash_attention_unified.cu -lcudart
if %ERRORLEVEL% EQU 0 (
    echo   SUCCESS: flash_attention_unified.dll compilada
) else (
    echo   ERRO: Falha ao compilar flash_attention_unified.dll
)
echo.

REM ============================================================
REM Validar DLLs compiladas
REM ============================================================
echo ============================================================
echo Validando DLLs compiladas...
echo ============================================================
echo.

set DLL_COUNT=0

for %%f in (cuda_attention.dll cuda_kernels.dll cuda_softmax.dll cuda_stream_manager.dll cuda_multi_stream_pipeline.dll cuda_async_prefetch.dll tensor_ops_cuda.dll flash_attention_unified.dll) do (
    if exist %%f (
        echo   [OK] %%f
        set /a DLL_COUNT+=1
    ) else (
        echo   [FALHOU] %%f nao encontrado
    )
)

echo.
echo ============================================================
echo Total de DLLs compiladas: %DLL_COUNT%/8
echo ============================================================
echo.

if %DLL_COUNT% EQU 8 (
    echo TODAS AS DLLS FORAM COMPILADAS COM SUCESSO!
    exit /b 0
) else (
    echo ALGUMAS DLLS FALHARAM - verifique os erros acima
    exit /b 1
)
