@echo off
REM Double-click to train a new ERL policy (roughly 20-60 minutes).
REM One line prints per generation. Ctrl+C stops early and still saves
REM the best policy found so far.
title Warehouse Robot Swarm - ERL training
call "%~dp0launch.bat" train
