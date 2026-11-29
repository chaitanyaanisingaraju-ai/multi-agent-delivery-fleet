@echo off
REM ===================================================================
REM  Shared launcher. Not meant to be double-clicked directly - use
REM  RUN_SIMULATION.bat and its siblings.
REM
REM  Step 1: find the project folder, wherever this file was saved.
REM  Step 2: find a Python that already has the packages and use it.
REM          On most machines this is all that is needed, because the
REM          packages are installed into a different Python than the
REM          one `py -3` picks.
REM  Step 3: if nothing usable is found, hand over to
REM          setup_and_run.ps1, which bootstraps pip and installs
REM          whatever is missing.
REM ===================================================================
setlocal enabledelayedexpansion

set "TASKNAME=%~1"
if "%TASKNAME%"=="" set "TASKNAME=fleet"

REM ---------- step 1: locate the project ----------
REM Saved files often end up in a Downloads or "Claude outputs" folder
REM rather than in the project itself, so look here, in the folders
REM beside this one, and a couple of levels up.
set "PROJ="
call :findproj "%~dp0."
if not defined PROJ call :findproj "%~dp0.."
if not defined PROJ call :findproj "%~dp0..\.."

if not defined PROJ (
    echo.
    echo   Could not find the warehouse project starting from:
    echo     %~dp0
    echo.
    echo   Looked for a folder containing src\warehouse_swarm\__init__.py
    echo   Move these files into the RLE folder - the one that already
    echo   contains scripts\ and src\ - and run this again.
    goto :done
)

cd /d "%PROJ%"
set "PYTHONPATH=%PROJ%\src"
echo.
echo Project folder: %PROJ%

REM ---------- step 2: find a Python that works ----------
echo.
echo Looking for a Python that has this project's packages...
set "PY="

REM Not newest-first: we want whichever one actually works.
for %%V in (3.12 3.11 3.13 3.14 3.10 3) do (
    if not defined PY (
        py -%%V -c "import numpy, yaml, pygame, networkx" >nul 2>&1
        if !errorlevel! equ 0 (
            set "PY=py -%%V"
            echo   using: py -%%V
        )
    )
)

if not defined PY (
    python -c "import numpy, yaml, pygame, networkx" >nul 2>&1
    if !errorlevel! equ 0 (
        set "PY=python"
        echo   using: python
    )
)

REM ---------- step 3: repair, or run ----------
if not defined PY (
    echo   None of them is ready. Handing over to the repair script...
    echo.
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_and_run.ps1" -Task %TASKNAME%
    goto :done
)

echo.
if /i "%TASKNAME%"=="fleet"       %PY% scripts\run_warehouse.py
if /i "%TASKNAME%"=="fleet-train" %PY% scripts\train_fleet.py --suite
if /i "%TASKNAME%"=="fleet-eval"  (
    %PY% scripts\evaluate_fleet.py
    %PY% scripts\plot_fleet.py
)
if /i "%TASKNAME%"=="live"     %PY% scripts\run_live.py
if /i "%TASKNAME%"=="erl"      %PY% scripts\run_simulation.py --controller erl --model models\warehouse_erl.npz
if /i "%TASKNAME%"=="astar"    %PY% scripts\run_simulation.py --controller astar
if /i "%TASKNAME%"=="train"    %PY% scripts\train_erl.py
if /i "%TASKNAME%"=="evaluate" %PY% scripts\evaluate_erl.py --model-path models\warehouse_erl.npz --robots 10 15 20
if /i "%TASKNAME%"=="plot"     %PY% scripts\plot_erl.py
if /i "%TASKNAME%"=="test"     %PY% -m pytest -q

goto :done


:findproj
REM Sets PROJ if %1, or any immediate subfolder of it, is the project.
if defined PROJ goto :eof
set "BASE=%~f1"
if exist "%BASE%\src\warehouse_swarm\__init__.py" set "PROJ=%BASE%"
if defined PROJ goto :eof
for /d %%D in ("%BASE%\*") do (
    if not defined PROJ (
        if exist "%%~fD\src\warehouse_swarm\__init__.py" set "PROJ=%%~fD"
    )
)
goto :eof


:done
echo.
echo ===================================================================
echo  Finished. Press any key to close this window.
echo ===================================================================
pause >nul
endlocal
