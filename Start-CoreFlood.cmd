@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=python"
if exist "venv\Scripts\python.exe" set "PYTHON=venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"
if exist "..\permeability-calculator\venv\Scripts\python.exe" if not exist ".venv\Scripts\python.exe" set "PYTHON=..\permeability-calculator\venv\Scripts\python.exe"
"%PYTHON%" -m streamlit run app.py --server.address=127.0.0.1 --server.port=8561
if errorlevel 1 pause
