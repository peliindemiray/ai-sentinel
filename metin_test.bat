@echo off
setlocal
cd /d "%~dp0"
title AI Sentinel metin testi
REM Klasor tasinsa da calissin diye sanal ortamin Python'u dogrudan kullanilir (activate gerekmez)
set "PY=%~dp0.venv\Scripts\python.exe"
set PYTHONUTF8=1
REM transformers 5: modelleri hizlandiran 'kernel' kodunu internetten indirmesin (Windows'ta hata veriyor)
set USE_HUB_KERNELS=NO
if not exist "%PY%" goto :err_no_setup
if not exist "backend\models\text\berturk\config.json" goto :err_no_model

echo Metin modeli, egitimde hic kullanilmayan TEST makaleleriyle olculuyor...
echo.
"%PY%" scripts\metin_test.py --demo-ornekleri
if errorlevel 1 goto :err_step
echo.
echo Bitti. Sonuclar: reports\metin_test\test\sonuc.md
echo Demo "Ornekler" listesi, modelin dogru bildigi test metinleriyle yenilendi (sunucuyu yeniden baslatin).
goto :end

:err_no_setup
echo [HATA] Once kurulum.bat calistirilmali.
goto :end

:err_no_model
echo [HATA] BERTurk modeli yok. Once metin_modeli_egit.bat calistirin.
goto :end

:err_step
echo [HATA] Test basarisiz oldu. Hata satirinin ekran goruntusunu gonderin.
goto :end

:end
pause
