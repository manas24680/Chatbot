@echo off
title Stop Chatbot
setlocal

echo Stopping Chatbot Backend (port 8000) and Frontend (port 5173)...

for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8000 " ^| findstr "LISTENING"') do (
    taskkill /PID %%a /F >nul 2>&1
    echo Stopped backend PID %%a
)

for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":5173 " ^| findstr "LISTENING"') do (
    taskkill /PID %%a /F >nul 2>&1
    echo Stopped frontend PID %%a
)

echo Done! (Ollama stays running in the system tray.)
timeout /t 2 /nobreak >nul
endlocal
