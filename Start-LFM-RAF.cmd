@echo off
cd /d "%~dp0"
py -3 free.py --no-deep-router --model lfm3:1.7b-qad-q4_0 %*
pause
