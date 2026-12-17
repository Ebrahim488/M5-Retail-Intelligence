@echo off
setlocal
cd /d "%~dp0"
if not exist "dashboard\app.py" (
  echo ERROR: dashboard\app.py was not found.
  echo Extract/copy this package into the M5_Full_Retail_Forecasting project root.
  pause
  exit /b 1
)
python -m streamlit run dashboard\app.py
if errorlevel 1 pause
