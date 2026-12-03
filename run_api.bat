@echo off
python -m pip install -r requirements-dev.txt
python scripts/train.py
python -m uvicorn app.main:app --reload
pause
