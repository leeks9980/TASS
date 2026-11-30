@echo off
call "%~dp0..\experiments\visual_motor_recording\scripts\validate_visual_signal_chain.cmd" %*
exit /b %errorlevel%
