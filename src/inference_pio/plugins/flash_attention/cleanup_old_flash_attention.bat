@echo off
REM =============================================================================
REM FLASH ATTENTION - CLEANUP SCRIPT
REM =============================================================================
REM
REM Script para arquivar/remover arquivos antigos do Flash Attention após
REM a migração para a nova estrutura.
REM
REM Uso:
REM   cleanup_old_flash_attention.bat [opções]
REM
REM Opções:
REM   dry-run     - Apenas mostrar o que seria feito (padrão)
REM   archive     - Mover arquivos para diretório archive/
REM   delete      - Remover arquivos permanentemente
REM   help        - Mostrar ajuda
REM
REM Autor: Inference PIO Team
REM Data: 2026-03-16
REM =============================================================================

setlocal EnableDelayedExpansion

REM =============================================================================
REM CONFIGURAÇÕES
REM =============================================================================

set SCRIPT_DIR=%~dp0
set CUDA_DIR=%SCRIPT_DIR%..\cuda
set ARCHIVE_DIR=%CUDA_DIR%\archive_flash_attention_old
set ACTION=dry-run

REM =============================================================================
REM PARSE DE ARGUMENTOS
REM =============================================================================

if "%~1"=="" goto default_action

if /i "%~1"=="dry-run" set ACTION=dry-run
if /i "%~1"=="archive" set ACTION=archive
if /i "%~1"=="delete" set ACTION=delete
if /i "%~1"=="help" goto show_help
if /i "%~1"=="-h" goto show_help
if /i "%~1"=="--help" goto show_help

goto start

:default_action
set ACTION=dry-run

:start

REM =============================================================================
REM HEADER
REM =============================================================================

echo.
echo =============================================================================
echo FLASH ATTENTION - CLEANUP DE ARQUIVOS ANTIGOS
echo =============================================================================
echo.
echo Ação: %ACTION%
echo.
echo Arquivos afetados:
echo.

REM =============================================================================
REM LISTA DE ARQUIVOS
REM =============================================================================

set FILES_TO_PROCESS=

REM Arquivos no diretório cuda/
if exist "%CUDA_DIR%\flash_attention.cu" (
    echo   [CUDA] flash_attention.cu
    set FILES_TO_PROCESS=!FILES_TO_PROCESS! "%CUDA_DIR%\flash_attention.cu"
)
if exist "%CUDA_DIR%\flash_attention_v3.cu" (
    echo   [CUDA] flash_attention_v3.cu
    set FILES_TO_PROCESS=!FILES_TO_PROCESS! "%CUDA_DIR%\flash_attention_v3.cu"
)
if exist "%CUDA_DIR%\flash_attention_unified.cu" (
    echo   [CUDA] flash_attention_unified.cu
    set FILES_TO_PROCESS=!FILES_TO_PROCESS! "%CUDA_DIR%\flash_attention_unified.cu"
)

REM Arquivos no diretório cuda/native_src/
if exist "%CUDA_DIR%\native_src\flash_attention.cu" (
    echo   [NATIVE] flash_attention.cu
    set FILES_TO_PROCESS=!FILES_TO_PROCESS! "%CUDA_DIR%\native_src\flash_attention.cu"
)
if exist "%CUDA_DIR%\native_src\flash_attention_v3.cu" (
    echo   [NATIVE] flash_attention_v3.cu
    set FILES_TO_PROCESS=!FILES_TO_PROCESS! "%CUDA_DIR%\native_src\flash_attention_v3.cu"
)
if exist "%CUDA_DIR%\native_src\flash_attention_unified.cu" (
    echo   [NATIVE] flash_attention_unified.cu
    set FILES_TO_PROCESS=!FILES_TO_PROCESS! "%CUDA_DIR%\native_src\flash_attention_unified.cu"
)

echo.

if "%FILES_TO_PROCESS%"=="" (
    echo [INFO] Nenhum arquivo antigo encontrado.
    echo.
    goto end
)

REM =============================================================================
REM CONFIRMAÇÃO
REM =============================================================================

if "%ACTION%"=="delete" (
    echo [ATENCAO] Esta ação irá PERMANENTEMENTE remover os arquivos listados.
    echo.
    set /p CONFIRM="Tem certeza que deseja continuar? (y/N): "
    if /i not "!CONFIRM!"=="y" (
        echo [INFO] Operação cancelada.
        goto end
    )
)

if "%ACTION%"=="archive" (
    echo [INFO] Arquivos serão movidos para: %ARCHIVE_DIR%
    echo.
)

REM =============================================================================
REM EXECUÇÃO
REM =============================================================================

if "%ACTION%"=="dry-run" (
    echo [DRY-RUN] Os seguintes arquivos seriam processados:
    for %%F in (%FILES_TO_PROCESS%) do (
        echo   - %%F
    )
    echo.
    echo [INFO] Execute com 'archive' ou 'delete' para aplicar.
    goto end
)

if "%ACTION%"=="archive" (
    echo [INFO] Criando diretório de arquivo...
    if not exist "%ARCHIVE_DIR%" mkdir "%ARCHIVE_DIR%"
    
    echo.
    echo [INFO] Movendo arquivos...
    
    for %%F in (%FILES_TO_PROCESS%) do (
        echo   Movendo: %%F
        move "%%F" "%ARCHIVE_DIR%\" >nul
        if errorlevel 1 (
            echo   [ERRO] Falha ao mover %%F
        ) else (
            echo   [OK] %%F movido
        )
    )
    
    echo.
    echo [SUCESSO] Arquivos arquivados em: %ARCHIVE_DIR%
    goto end
)

if "%ACTION%"=="delete" (
    echo.
    echo [INFO] Removendo arquivos...
    
    for %%F in (%FILES_TO_PROCESS%) do (
        echo   Removendo: %%F
        del "%%F" >nul
        if errorlevel 1 (
            echo   [ERRO] Falha ao remover %%F
        ) else (
            echo   [OK] %%F removido
        )
    )
    
    echo.
    echo [SUCESSO] Arquivos removidos.
    goto end
)

REM =============================================================================
REM HELP
REM =============================================================================

:show_help
echo.
echo Uso: cleanup_old_flash_attention.bat [opções]
echo.
echo Opções:
echo   dry-run     - Apenas mostrar o que seria feito (padrão)
echo   archive     - Mover arquivos para diretório archive/
echo   delete      - Remover arquivos permanentemente
echo   help        - Mostrar esta ajuda
echo.
echo Exemplos:
echo   cleanup_old_flash_attention.bat dry-run
echo   cleanup_old_flash_attention.bat archive
echo   cleanup_old_flash_attention.bat delete
echo.
goto end

REM =============================================================================
REM FIM
REM =============================================================================

:end
echo.
echo =============================================================================
echo.
endlocal
exit /b 0
