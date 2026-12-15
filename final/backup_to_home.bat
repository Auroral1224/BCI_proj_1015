@echo off
rem Double-click before leaving the lab: copy final\recordings, logs, profiles to the home PC.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0backup_to_home.ps1"
pause
