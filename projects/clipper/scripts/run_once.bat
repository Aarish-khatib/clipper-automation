@echo off
REM clippergod — one full cycle, then keep the window open so failures stay readable.
setlocal
cd /d "%~dp0"
"..\..\..\.venv\Scripts\python.exe" -m cg run %*
echo.
echo Finished. Full log: ..\logs\clipper.log
pause
