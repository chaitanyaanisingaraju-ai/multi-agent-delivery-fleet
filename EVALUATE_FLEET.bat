@echo off
REM Compares every trained team and baseline on held-out days, then draws the figures.
title Warehouse Fleet - Evaluation
call "%~dp0launch.bat" fleet-eval
