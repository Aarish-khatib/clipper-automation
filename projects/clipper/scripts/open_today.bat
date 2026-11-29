@echo off
rem Open today's upload folders (and the dashboard) in one click.
rem Nothing here writes or moves a file: it only opens the windows you upload from.
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "PY=..\..\..\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Python environment not found: %PY%
  echo Run SETUP.md section 2 first ^(python -m venv .venv ...^).
  pause
  exit /b 1
)

rem Ask the project where "today" is: yesteryear-safe, and it prints the exact
rem folders the pipeline used, so this launcher can never drift from the code.
for /f "usebackq delims=" %%L in (`%PY% -m cg wheretoday 2^>nul`) do (
  echo %%L
  set "LAST=%%L"
  if not "%%~L"=="" if not defined _first (
    set "_first=%%L"
    start "" "%%L"
  )
)

if not defined _first (
  echo No upload folder for today yet - run a cycle first: run_once.bat
  pause
  exit /b 0
)

echo Dashboard: http://127.0.0.1:8765/
start "" "%PY%" -m cg dashboard --open
endlocal
