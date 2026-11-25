@echo off
rem Double-click to start the denoiser with your saved settings.
cd /d "%~dp0"
python mic_denoise.py run
pause
