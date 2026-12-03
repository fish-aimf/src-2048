@echo off
cd /d "%~dp0..\.."
python src\followup\heuristic_weights.py
cd analysis
python heuristic_weights.py
pause
