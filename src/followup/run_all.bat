@echo off
rem Runs both follow-up experiments one after another (3 worker processes, idle priority),
rem then prints the summary. Safe to stop and restart: finished games are skipped.
cd /d "%~dp0..\.."

python src\followup\mcts_rollouts.py --objective 2 --boards 3x3,4x4 --games 1000
python src\followup\decision_agreement.py --objective 2 --boards 3x3 --games 500 --max_depth 8
python src\followup\decision_agreement.py --objective 2 --boards 4x4 --games 300 --max_depth 6
python src\followup\decision_agreement.py --objective 1 --boards 3x3 --games 500 --max_depth 8
python src\followup\mcts_rollouts.py --objective 2 --boards 5x5 --games 500
python src\followup\decision_agreement.py --objective 1 --boards 4x4 --games 300 --max_depth 8 --every 10

cd analysis
python followup.py
pause
