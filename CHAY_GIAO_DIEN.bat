@echo off
title Giao dien robot
cd /d "%~dp0camera"
"%LocalAppData%\Programs\Python\Python312\python.exe" QT_designer.py
if errorlevel 1 pause
