@echo off
REM Double-click to run the same warehouse with the original A* planner,
REM for a side-by-side comparison against the learned policy.
title Warehouse Robot Swarm - A* baseline
call "%~dp0launch.bat" astar
