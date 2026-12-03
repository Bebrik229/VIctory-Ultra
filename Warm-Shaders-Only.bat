@echo off
setlocal EnableExtensions
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\launch-victory.ps1" -WarmOnly %*
if not "%VICTORY_NO_PAUSE%"=="1" pause
