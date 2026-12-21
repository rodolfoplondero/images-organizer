@echo off
rem Cria o ambiente Python 3.12 e instala as dependencias (rodar uma vez).
cd /d "%~dp0"
py -3.12 --version >nul 2>&1
if errorlevel 1 (
    echo Python 3.12 nao encontrado. Instale em https://www.python.org/downloads/ e rode de novo.
    pause
    exit /b 1
)
if not exist ".venv\Scripts\python.exe" py -3.12 -m venv .venv
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Falha ao instalar as dependencias.
    pause
    exit /b 1
)
echo.
echo Pronto. Abra "Organizar Fotos.bat".
pause
