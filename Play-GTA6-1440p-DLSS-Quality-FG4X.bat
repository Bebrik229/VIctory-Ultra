@echo off
setlocal EnableExtensions
chcp 65001 >nul
set "TITLE_ARG="
if /I "%~x1"==".exe" if exist "%~1" (
    set "TITLE_ARG=-TitleExe ""%~1"""
    shift
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\launch-victory.ps1" -Console series-x -Output 2560x1440 -Upscaler dlss -UpscaleMode quality -FrameGen 4 -FgType auto %TITLE_ARG% %1 %2 %3 %4 %5 %6 %7 %8 %9
if errorlevel 1 if not "%VICTORY_NO_PAUSE%"=="1" pause
