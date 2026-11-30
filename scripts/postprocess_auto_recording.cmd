@echo off
call "%~dp0..\experiments\visual_motor_recording\scripts\postprocess_auto_recording.cmd" %*
exit /b %errorlevel%
