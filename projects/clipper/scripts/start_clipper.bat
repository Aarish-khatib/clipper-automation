@echo off
REM clippergod — resident scheduler. Runs at startup and at every run time in
REM config/settings.yaml. Leave this window open; close it to stop the automation.
setlocal
cd /d "%~dp0"
title clippergod scheduler
"..\..\..\.venv\Scripts\python.exe" -m cg loop
echo.
echo Scheduler stopped. Full log: ..\logs\clipper.log
pause
