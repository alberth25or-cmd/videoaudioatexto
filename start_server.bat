@echo off
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set PYTHONWARNINGS=ignore::UserWarning
rem Carga las variables desde .env si existe
if exist "%~dp0.env" (
    for /f "usebackq tokens=1,* delims==" %%A in ("%~dp0.env") do set %%A=%%B
)

echo Cerrando servidor anterior (si existe)...
powershell -Command "Get-Process -Name python -ErrorAction SilentlyContinue | Stop-Process -Force"
timeout /t 2 /nobreak >nul

echo.
echo  Audio Transcriber - Iniciando servidor...
echo  Abre en tu navegador: http://localhost:8000
echo.
py -3.13 "%~dp0server.py"
pause
