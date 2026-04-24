@echo off
REM Wrapper to run the PowerShell setup script from cmd/Anaconda Prompt
REM Usage: setup_env.cmd

SET PS1=%~dp0setup_env.ps1
echo Running PowerShell setup script: %PS1%
powershell -NoProfile -ExecutionPolicy RemoteSigned -File "%PS1%"
if %ERRORLEVEL% NEQ 0 (
    echo PowerShell script exited with error %ERRORLEVEL%.
    pause
)
