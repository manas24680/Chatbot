@echo off
title Chatbot Launcher
setlocal

echo Starting Chatbot...

:: 1. Start Ollama if it is not already listening on port 11434
netstat -ano | findstr ":11434 " | findstr "LISTENING" >nul 2>&1
if errorlevel 1 (
    if exist "%LOCALAPPDATA%\Programs\Ollama\ollama app.exe" (
        echo Starting Ollama...
        start "" "%LOCALAPPDATA%\Programs\Ollama\ollama app.exe"
    ) else (
        echo [Note] Ollama app not found at default path. Start Ollama manually if needed.
    )
) else (
    echo Ollama is already running.
)

:: 2. Start Backend (FastAPI on :8000) if not already listening
netstat -ano | findstr ":8000 " | findstr "LISTENING" >nul 2>&1
if errorlevel 1 (
    echo Starting Backend on http://127.0.0.1:8000 ...
    start "Chatbot Backend" /D "%~dp0backend" cmd /k ".\venv\Scripts\python.exe -m uvicorn app.main:app --port 8000"
) else (
    echo Backend is already running on port 8000.
)

:: 3. Start Frontend (Vite on :5173) if not already listening
netstat -ano | findstr ":5173 " | findstr "LISTENING" >nul 2>&1
if errorlevel 1 (
    echo Starting Frontend on http://localhost:5173 ...
    start "Chatbot Frontend" /D "%~dp0frontend" cmd /k "npm.cmd run dev"
) else (
    echo Frontend is already running on port 5173.
)

:: 4. Wait briefly and open browser
echo Waiting for servers to get ready...
timeout /t 4 /nobreak >nul
start "" "http://localhost:5173"

echo.
echo Chatbot is live at http://localhost:5173
echo Keep the Backend and Frontend windows open while using the app.
echo To stop them anytime, double-click stop_chatbot.bat.
timeout /t 3 /nobreak >nul
endlocal
