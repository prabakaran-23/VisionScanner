@echo off
echo ==================================================
echo Starting VisionScanner 2026 ...
echo ==================================================
echo.

:: Start Flask server in background without blocking
start /B py -3.11 app.py

:: Give Flask a moment to initialize
timeout /t 3 /nobreak >nul

:: Automatically open browser
start http://localhost:5000

echo Server is running! Press any key or close this window to exit (you might need to close python manually if window is closed).
pause
