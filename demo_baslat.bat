@echo off
setlocal
cd /d "%~dp0"
title AI Sentinel sunucu
REM Klasor tasinsa da calissin diye sanal ortamin Python'u dogrudan kullanilir (activate gerekmez)
set "PY=%~dp0.venv\Scripts\python.exe"
set PYTHONUTF8=1
REM transformers 5: modelleri hizlandiran 'kernel' kodunu internetten indirmesin (Windows'ta hata veriyor)
set USE_HUB_KERNELS=NO
if not exist "backend\run.py" goto :err_not_extracted
if not exist "%PY%" goto :err_no_setup
if not exist "frontend\dist\index.html" echo [UYARI] Arayuz derlenmemis; yalnizca API calisacak. kurulum.bat dosyasini calistirin.
echo Tarayicida acin:  http://127.0.0.1:8000     API belgeleri: http://127.0.0.1:8000/docs
echo Kapatmak icin bu pencerede Ctrl+C
echo.
cd backend
"%PY%" run.py
goto :end

:err_not_extracted
echo [HATA] Zip'i once tamamen cikarin - sag tik, "Tumunu ayikla" - sonra bu dosyayi calistirin.
goto :end

:err_no_setup
echo [HATA] Kurulum yapilmamis. Once kurulum.bat dosyasini cift tiklayin.
goto :end

:end
pause
