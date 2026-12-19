@echo off
REM Train overnight on Windows: continues the pipeline and pauses at 08:00.
cd /d "%~dp0.."
if "%CK%"=="" set CK=ckpt
if "%STOP_AT%"=="" set STOP_AT=08:00
if "%PLAN%"=="" set PLAN=fast
if exist "%CK%\PAUSE" del "%CK%\PAUSE"
if not exist logs mkdir logs
python pipeline.py --plan %PLAN% --ckpt %CK% --stop_at %STOP_AT% %* >> logs\night.log 2>&1
