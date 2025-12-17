@echo off
echo ============================================
echo    EMSI Chatbot Lab 3 - Startup Script
echo ============================================
echo.

:: Navigate to Lab 3 directory
cd /d "%~dp0"

:: Check if Python is available
python --version >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Python is not installed or not in PATH
    pause
    exit /b 1
)

:: Check if Ollama is running
curl -s http://localhost:11434/api/version >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [WARNING] Ollama does not appear to be running.
    echo [INFO] Please start Ollama first: ollama serve
    echo.
)

:: Start FastAPI Backend in a new window
echo [1/2] Starting FastAPI Backend on port 3000...
start "FastAPI Backend" cmd /k "python -m uvicorn src.api:app --host 0.0.0.0 --port 3000 --reload"

:: Wait a moment for backend to initialize
timeout /t 3 /nobreak >nul

:: Start Streamlit Frontend in a new window
echo [2/2] Starting Streamlit Frontend on port 8501...
start "Streamlit Frontend" cmd /k "streamlit run app.py --server.port 8501"

echo.
echo ============================================
echo    Both services are starting...
echo ============================================
echo.
echo    FastAPI Backend:  http://localhost:3000
echo    API Docs (Swagger): http://localhost:3000/docs
echo    Streamlit Frontend: http://localhost:8501
echo.
echo Press any key to exit this window...
pause >nul
