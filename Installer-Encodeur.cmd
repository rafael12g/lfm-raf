@echo off
cd /d "%~dp0"
echo Installation locale des dependances CPU ONNX et tokenizers dans .venv.
echo Aucun changement de pilote GPU ni installation Ollama.
py -3 -m venv .venv
if errorlevel 1 goto error
".venv\Scripts\python.exe" -m pip install onnxruntime tokenizers
if errorlevel 1 goto error
".venv\Scripts\python.exe" free.py --self-test
if errorlevel 1 goto error
".venv\Scripts\python.exe" benchmark_moe.py
if errorlevel 1 goto error
echo Installation et tests termines. Lancer Lancer-HELIOS.cmd.
pause
exit /b 0
:error
echo Installation ou test non valide. La version NOVA reste accessible avec py -3 free.py --no-deep-router.
pause
exit /b 1
