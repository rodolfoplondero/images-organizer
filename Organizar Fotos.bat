@echo off
rem Abre a janela do organizador de fotos.
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo Rode setup.bat primeiro.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" organize.py %*
