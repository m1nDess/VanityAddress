@echo off
rem Vanity Address - local GPU vanity address generator for Ethereum and TRON (seed phrases and private keys)
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  python -m venv .venv || goto :err
)
".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check -r requirements.txt || goto :err
".venv\Scripts\python.exe" app\server.py %*
goto :eof
:err
echo.
echo Setup failed. Needs Python 3.10+ (python.org) and a recent NVIDIA driver.
pause
