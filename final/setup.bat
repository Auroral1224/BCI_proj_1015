@echo off
rem Double-click: one-time setup of the Python environment on this computer.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
pause
