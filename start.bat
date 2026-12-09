@echo off
REM One-click start for Windows. First run installs everything.
cd /d "%~dp0"
if not exist venv (
  py -m venv venv
  call venv\Scripts\activate
  python -m pip install --upgrade pip
  pip install -r requirements.txt
) else (
  call venv\Scripts\activate
)
start "" http://127.0.0.1:8000
uvicorn app.main:app --port 8000
pause
