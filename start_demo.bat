@echo off
chcp 65001 >nul
cd /d "%~dp0"
python -B demo_app.py --host 127.0.0.1 --port 8765 --open-browser
pause
