@echo off
setlocal
cd /d "%~dp0"
title AI Sentinel - sadece egitim (pencereyi kapatmayin)
REM Veri uretimi bitti; bu dosya yalnizca egitim + test yapar (yaklasik 3-4 saat).
REM Baslamadan once mevcut modeli training\data\model_yedekleri\ altina yedekler.
REM Yarida kalirsa ayni dosyayi bastan calistirin.
set "PY=%~dp0.venv\Scripts\python.exe"
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
set USE_HUB_KERNELS=NO
set LOG=sadece_egitim_gunlugu.txt
if not exist "%PY%" goto :err_no_setup

REM Ollama modelleri ekran kartinda kalmasin
ollama stop gemma3:4b >nul 2>nul
ollama stop qwen3:4b-instruct-2507-q4_K_M >nul 2>nul

echo ==== sadece egitim basladi: %date% %time% ====>> %LOG%
echo Baslangic: %time%
echo Pencereyi kapatmayin, bilgisayari uykuya almayin, havalandirmayi acik tutun.
echo Ilerleme: %LOG%
echo.

echo [0/3] Mevcut model yedekleniyor...
"%PY%" scripts\model_yedekle.py pilot_2412
"%PY%" scripts\model_yedekle.py pilot_2412 >> %LOG% 2>&1

echo [1/3] Veri seti hazirlaniyor...
echo ==== [1/3] veri seti %time% ====>> %LOG%
"%PY%" training\text\prepare_dataset.py --input training\data\generated\all_articles.csv training\data\generated\ek_*.csv --sabit-test training\data\generated\ek_oyku.csv >> %LOG% 2>&1
if errorlevel 1 goto :err_step
"%PY%" training\text\train_tfidf.py >> %LOG% 2>&1

echo [2/3] Model egitimi (yaklasik 3-4 saat)...
echo ==== [2/3] egitim %time% ====>> %LOG%
"%PY%" training\text\train_transformer.py --epochs 15 >> %LOG% 2>&1
if errorlevel 1 goto :err_step
echo       bitti: %time%

echo [3/3] Test...
echo ==== [3/3] test %time% ====>> %LOG%
"%PY%" scripts\metin_test.py --demo-ornekleri >> %LOG% 2>&1
echo ==== sadece egitim bitti: %date% %time% ====>> %LOG%
echo.
echo HEPSI BITTI: %time%   Sonuclar: reports\metin_test\test\sonuc.md
goto :end

:err_no_setup
echo [HATA] Once kurulum.bat calistirilmali.
goto :end

:err_step
echo [HATA] Bir adim basarisiz oldu. %LOG% dosyasinin sonuna bakin (ya da Claude'a soyleyin).
echo ==== HATA ile durdu: %time% ====>> %LOG%
goto :end

:end
pause
