@echo off
python "%~dp0cuda-compiler-serial.py" %*
exit /b %errorlevel%
