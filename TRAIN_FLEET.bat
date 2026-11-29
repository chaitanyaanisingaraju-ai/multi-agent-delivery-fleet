@echo off
REM Trains every delivery-fleet team used in the comparison (about 50 minutes).
REM Needs PyTorch; without it use:  py -3.12 scripts\train_fleet.py --method ccem
title Warehouse Fleet - Training
call "%~dp0launch.bat" fleet-train
