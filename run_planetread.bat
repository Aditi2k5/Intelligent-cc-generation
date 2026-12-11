@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Python environment missing. Run setup_planetread.bat first.
  exit /b 1
)
call .venv\Scripts\activate.bat
start http://127.0.0.1:8000
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
