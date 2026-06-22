@echo off
chcp 65001 >nul
cd /d "%~dp0"
python -B nitrogen_level_demo_app.py --host 127.0.0.1 --port 8772 --open-browser
pause
