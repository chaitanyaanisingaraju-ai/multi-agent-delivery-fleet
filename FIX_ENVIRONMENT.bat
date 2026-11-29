@echo off
REM ===================================================================
REM  Run this if the other shortcuts report a problem.
REM
REM  It lists every Python on this machine, says which packages each is
REM  missing, restores pip if it has gone missing, installs what the
REM  project needs, and then tells you which interpreter to use. It
REM  does not start the simulation.
REM ===================================================================
title Warehouse Robot Swarm - environment repair
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_and_run.ps1" -Task check
echo.
echo ===================================================================
echo  Press any key to close this window.
echo ===================================================================
pause >nul
