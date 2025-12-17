# EMSI Chatbot Lab 3 - PowerShell Startup Script
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "   EMSI Chatbot Lab 3 - Startup Script" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

# Navigate to script directory
Set-Location $PSScriptRoot

# Check Ollama status
try {
    $ollamaCheck = Invoke-RestMethod -Uri "http://localhost:11434/api/version" -Method Get -ErrorAction SilentlyContinue
    Write-Host "[OK] Ollama is running" -ForegroundColor Green
} catch {
    Write-Host "[WARNING] Ollama does not appear to be running." -ForegroundColor Yellow
    Write-Host "[INFO] Please start Ollama first: ollama serve" -ForegroundColor Yellow
    Write-Host ""
}

# Start FastAPI Backend
Write-Host "[1/2] Starting FastAPI Backend on port 3000..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$PSScriptRoot'; python -m uvicorn src.api:app --host 0.0.0.0 --port 3000 --reload"

# Wait for backend
Start-Sleep -Seconds 3

# Start Streamlit Frontend
Write-Host "[2/2] Starting Streamlit Frontend on port 8501..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$PSScriptRoot'; streamlit run app.py --server.port 8501"

Write-Host ""
Write-Host "============================================" -ForegroundColor Green
Write-Host "   Both services are starting..." -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Green
Write-Host ""
Write-Host "   FastAPI Backend:   http://localhost:3000" -ForegroundColor White
Write-Host "   API Docs (Swagger): http://localhost:3000/docs" -ForegroundColor White
Write-Host "   Streamlit Frontend: http://localhost:8501" -ForegroundColor White
Write-Host ""
