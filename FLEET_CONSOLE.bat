@echo off
REM ===================================================================
REM  Warehouse fleet operations console.
REM
REM  A shift on the warehouse floor: delivery robots bid for orders,
REM  route around busy aisles, recharge, break down and cover for each
REM  other.  Inspect and command any robot, and switch the controller,
REM  the allocation protocol, the scenario or the fleet size while it runs.
REM ===================================================================
title Warehouse Fleet Operations
call "%~dp0launch.bat" fleet
