@echo off
setlocal
python "%~dp0mission_control.py" --open
if errorlevel 1 pause
endlocal
