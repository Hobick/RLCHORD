@echo off
cd /d "%~dp0.."
if "%CK%"=="" set CK=ckpt
type nul > "%CK%\PAUSE"
echo pause requested: training will save and stop within a batch
