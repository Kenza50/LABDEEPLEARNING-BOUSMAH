@echo off
echo Installing dependencies...
..\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt

echo Running ingestion...
..\Scripts\python.exe src/ingestion.py

echo Setup complete! You can now run 'run_chatbot.bat'.
pause
