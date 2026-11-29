@echo off
REM clippergod — local dashboard at http://127.0.0.1:8765 (opens your browser).
setlocal
cd /d "%~dp0"
"..\..\..\.venv\Scripts\python.exe" -m cg dashboard --open
pause
