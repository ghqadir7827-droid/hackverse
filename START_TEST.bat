@echo off
title Neural Job Matching Engine - Verification Tests
echo =====================================================================
echo    RUNNING LIVE VERIFICATION FOR NEURAL MATCHING ENGINE
echo =====================================================================
echo.
cd /d "%~dp0"
echo 1. Running Unit Test Suite (10 Tests)...
python -m unittest tests/test_engine.py
echo.
echo 2. Testing Live Matching API & Personalized Feed...
python verify_api.py
echo.
pause
