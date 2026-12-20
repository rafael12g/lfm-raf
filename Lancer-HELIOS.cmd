@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" free.py --show-thinking
) else (
  echo Encodeur neuronal optionnel : lancer Installer-Encodeur.cmd si necessaire.
  py -3 free.py --show-thinking
)
pause
