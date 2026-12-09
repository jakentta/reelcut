@echo off
rem Starts Reelcut from this folder (for trying it out before the .exe exists).
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" -m reelcut
