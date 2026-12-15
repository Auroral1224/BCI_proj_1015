@echo off
rem Double-click to start the SSVEP car in simulation mode (no headset, no car).
cd /d "%~dp0.."
".venv\Scripts\python.exe" -m final.ssvep_car --profile mockbase3 --mock-eeg --mock-car --windowed
pause
