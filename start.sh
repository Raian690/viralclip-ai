#!/usr/bin/env bash
# One-click start for Mac/Linux. First run installs everything.
cd "$(dirname "$0")"
if [ ! -d venv ]; then python3 -m venv venv && . venv/bin/activate && pip install -r requirements.txt; else . venv/bin/activate; fi
(sleep 2; (xdg-open http://127.0.0.1:8000 || open http://127.0.0.1:8000) >/dev/null 2>&1) &
uvicorn app.main:app --port 8000
