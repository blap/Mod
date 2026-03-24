@echo off
REM Script para eliminar diretório common/

echo ================================================================
echo ELIMINACAO DO DIRETORIO common/
echo ================================================================

echo.
echo Diretorio: %CD%\src\inference_pio\common
echo.

REM Verificar se diretório existe
if not exist "src\inference_pio\common" (
    echo ERRO: Diretorio common/ nao existe
    exit /b 1
)

REM Contar arquivos
echo Contando arquivos...
dir /s /b src\inference_pio\common\*.py | find /c ".py" > temp_count.txt
set /p file_count=<temp_count.txt
del temp_count.txt
echo Arquivos Python: %file_count%

REM Eliminar diretório
echo.
echo Eliminando diretorio common/...
rmdir /s /q src\inference_pio\common

REM Verificar se foi eliminado
if exist "src\inference_pio\common" (
    echo ERRO: Diretorio ainda existe
    exit /b 1
) else (
    echo.
    echo ================================================================
    echo SUCESSO: Diretorio common/ eliminado!
    echo ================================================================
    exit /b 0
)
