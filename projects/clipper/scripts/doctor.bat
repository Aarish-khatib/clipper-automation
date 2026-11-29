@echo off
REM clippergod — environment check: ffmpeg, whisper model, permissions, disk.
setlocal
cd /d "%~dp0"
"..\..\..\.venv\Scripts\python.exe" -m cg doctor %*
echo.
pause
