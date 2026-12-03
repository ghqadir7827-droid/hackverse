@echo off
title Neural Job Matching Engine - Server
echo =====================================================================
echo    STARTING NEURAL JOB-CANDIDATE MATCHING ENGINE (MVP v1.0)
echo =====================================================================
echo.
echo Launching Uvicorn Server on http://127.0.0.1:8000 ...
echo.
cd /d "%~dp0"
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
pause
