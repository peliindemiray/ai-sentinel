@echo off
setlocal
cd /d "%~dp0"
title BERTurk kurulum
REM Klasor tasinsa da calissin diye sanal ortamin Python'u dogrudan kullanilir (activate gerekmez)
set "PY=%~dp0.venv\Scripts\python.exe"
set PYTHONUTF8=1
REM transformers 5: modelleri hizlandiran 'kernel' kodunu internetten indirmesin (Windows'ta hata veriyor)
set USE_HUB_KERNELS=NO
if not exist "%PY%" goto :err_no_setup
"%PY%" scripts\berturk_test.py
goto :end

:err_no_setup
echo [HATA] Once kurulum.bat calistirilmali.
goto :end

:end
pause
