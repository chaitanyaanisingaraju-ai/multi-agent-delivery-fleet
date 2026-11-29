@echo off
REM ===================================================================
REM  The live warehouse operations console.
REM
REM  A continuously running floor: robots take a new job the moment
REM  they finish one, you can inspect any robot's telemetry, and you
REM  can redirect any robot to any shelf or dispatch bay while it runs.
REM  It ends when you close it.
REM ===================================================================
title Warehouse Operations Console
call "%~dp0launch.bat" live
