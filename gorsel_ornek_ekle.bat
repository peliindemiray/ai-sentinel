@echo off
setlocal
cd /d "%~dp0"
title AI Sentinel gorsel ornekleri
REM training\data\gorsel_ornekleri\gercek ve \yapay klasorlerindeki gorselleri modelden gecirir,
REM dogru tahmin edilenlerden her siniftan 3 tanesini Hakkinda > Ornek analizler listesine ekler.
REM Sunucu kapaliyken calistirin.
set "PY=%~dp0.venv\Scripts\python.exe"
set PYTHONUTF8=1
if not exist "%PY%" goto :err_no_setup
if not exist "backend\models\image\convnext_tiny\model.pt" goto :err_no_model
if not exist "training\data\gorsel_ornekleri" goto :err_no_data

"%PY%" scripts\gorsel_ornek_ekle.py --adet 3
if errorlevel 1 goto :err_step
echo.
echo Bitti. Sunucuyu yeniden baslatin: demo_baslat.bat
goto :end

:err_no_setup
echo [HATA] Once kurulum.bat calistirilmali.
goto :end

:err_no_model
echo [HATA] Gorsel modeli yok: backend\models\image\convnext_tiny\model.pt
goto :end

:err_no_data
echo [HATA] training\data\gorsel_ornekleri klasoru yok.
echo Icinde "gercek" ve "yapay" adli iki klasor olmali (Beren'in gonderdigi zip'i buraya acin).
goto :end

:err_step
echo [HATA] Islem basarisiz oldu. Hata satirinin ekran goruntusunu gonderin.
goto :end

:end
pause
