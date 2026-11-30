@echo off
call "%~dp0..\experiments\visual_motor_recording\scripts\analyze_fly_recording.cmd" %*
exit /b %errorlevel%
