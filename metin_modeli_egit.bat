@echo off
setlocal
cd /d "%~dp0"
title AI Sentinel metin modeli egitimi
REM Klasor tasinsa da calissin diye sanal ortamin Python'u dogrudan kullanilir (activate gerekmez)
set "PY=%~dp0.venv\Scripts\python.exe"
set PYTHONUTF8=1
REM transformers 5: modelleri hizlandiran 'kernel' kodunu internetten indirmesin (Windows'ta hata veriyor)
set USE_HUB_KERNELS=NO
if not exist "%PY%" goto :err_no_setup
if not exist "training\data\generated\all_articles.csv" goto :err_no_data

echo [1/3] Veri seti hazirlaniyor: etiketler, temizlik, belge bazli train/val/test bolme...
REM ek_*.csv: ekipten gelen, clean_external.py ile temizlenmis ek veri dosyalari (varsa otomatik eklenir)
REM ek_oyku.csv: farkli yontemle uretilmis dis veri; her zaman TEST kumesinde tutulur (modelin genellemesini olcmek icin)
"%PY%" training\text\prepare_dataset.py --input training\data\generated\all_articles.csv training\data\generated\ek_*.csv --sabit-test training\data\generated\ek_oyku.csv
if errorlevel 1 goto :err_step

echo.
echo [2/3] Baseline: TF-IDF + Logistic Regression...
"%PY%" training\text\train_tfidf.py
if errorlevel 1 goto :err_step

echo.
echo [3/3] BERTurk egitimi. Ayarlar GPU bellegine gore otomatik secilir...
REM En fazla 15 tur; dogrulama skoru 2 tur ust uste iyilesmezse erken durur (en iyi tur saklanir)
"%PY%" training\text\train_transformer.py --epochs 15
if errorlevel 1 goto :err_step

echo.
echo Bitti. Sunucuyu yeniden baslatin: demo_baslat.bat
goto :end

:err_no_setup
echo [HATA] Once kurulum.bat calistirilmali.
goto :end

:err_no_data
echo [HATA] training\data\generated\all_articles.csv yok. Once veri_uret.bat ile veri uretin.
goto :end

:err_step
echo [HATA] Yukaridaki adim basarisiz oldu. Hata satirinin ekran goruntusunu gonderin.
goto :end

:end
pause
