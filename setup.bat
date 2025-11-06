@echo off
echo ========================================
echo  Call Triage System - Setup Script
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python no esta instalado. Por favor instala Python 3.11 o superior.
    pause
    exit /b 1
)

echo [1/5] Verificando Python... OK
echo.

REM Check if .env file exists
if not exist .env (
    echo [2/5] Creando archivo .env desde .env.example...
    copy .env.example .env
    echo.
    echo [IMPORTANTE] Por favor edita el archivo .env con tus credenciales de Azure:
    echo   - AZURE_OPENAI_API_KEY
    echo   - AZURE_OPENAI_ENDPOINT
    echo   - AZURE_OPENAI_DEPLOYMENT_NAME
    echo   - AZURE_SPEECH_KEY
    echo   - AZURE_SPEECH_REGION
    echo.
    pause
) else (
    echo [2/5] Archivo .env ya existe... OK
)

echo.
echo [3/5] Creando entorno virtual...
if not exist venv (
    python -m venv venv
    echo Entorno virtual creado.
) else (
    echo Entorno virtual ya existe.
)

echo.
echo [4/5] Activando entorno virtual e instalando dependencias...
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt

REM Create uploads directory
if not exist uploads (
    mkdir uploads
    echo Directorio uploads creado.
)

echo.
echo [5/5] Instalacion completa!
echo.
echo ========================================
echo  Como ejecutar el proyecto:
echo ========================================
echo.
echo 1. Activa el entorno virtual:
echo    venv\Scripts\activate.bat
echo.
echo 2. Ejecuta la aplicacion:
echo    python main.py
echo.
echo 3. Abre tu navegador en:
echo    http://localhost:8000
echo.
echo ========================================
echo  Comandos utiles:
echo ========================================
echo.
echo - Ejecutar pruebas:
echo   pytest tests/ -v
echo.
echo - Ejecutar con Docker:
echo   docker build -t call-triage .
echo   docker run -p 8000:8000 --env-file .env call-triage
echo.
echo ========================================
pause
