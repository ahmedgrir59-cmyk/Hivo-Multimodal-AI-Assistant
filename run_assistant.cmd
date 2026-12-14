@echo off
setlocal
set "PROJECT_ROOT=%~dp0"
set "PYTHON=%PROJECT_ROOT%.venv-mediapipe\Scripts\python.exe"

if not exist "%PYTHON%" (
  echo Project-local .venv-mediapipe Python was not found.
  exit /b 1
)

set "PYTHONPATH=%PROJECT_ROOT%src"
"%PYTHON%" -B -m multimodal_assistant
exit /b %ERRORLEVEL%
