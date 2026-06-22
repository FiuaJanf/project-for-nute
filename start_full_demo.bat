@echo off
chcp 65001 >nul
cd /d "%~dp0"
python -B full_demo_app.py --host 127.0.0.1 --port 8770 --open-browser
pause
