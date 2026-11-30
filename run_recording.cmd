@echo off
cd /d "%~dp0"
call "%~dp0experiments\visual_motor_recording\scripts\run_full_cns.cmd" --no-auto-protocol --no-fixed-body --actuation-mode safe %*
exit /b %errorlevel%
