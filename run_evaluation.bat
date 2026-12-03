@echo off
python -m pip install -r requirements-dev.txt
python scripts/train.py
python scripts/evaluate.py --users 1000
pause
