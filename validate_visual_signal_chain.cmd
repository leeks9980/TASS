@echo off
call "%~dp0experiments\visual_motor_recording\scripts\validate_visual_signal_chain.cmd" %*
exit /b %errorlevel%
