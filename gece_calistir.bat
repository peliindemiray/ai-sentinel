@echo off
setlocal
cd /d "%~dp0"
title AI Sentinel - gece calismasi (pencereyi kapatmayin)
REM Dort adimi arka arkaya, kendi kendine calistirir. Ayrintilar: gece_gunlugu.txt
REM   1) yeni makalelerden veri (700 pasaja kadar; yapilanlar atlanir)  2) egitim  3) test
REM   Cumle cumle uretim cok yavas (dakikada ~1 satir) oldugu icin gece zincirinden cikarildi;
REM   istenirse veri_uret_cumle.bat ayrica calistirilir.
set "PY=%~dp0.venv\Scripts\python.exe"
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
set USE_HUB_KERNELS=NO
set LOG=gece_gunlugu.txt
set YEREL=gemma3:4b,qwen3:4b-instruct-2507-q4_K_M
set HEPSI=%YEREL%
if exist "training\gemini_api_key.txt" set HEPSI=%YEREL%,gemini:gemini-flash-latest
if not exist "%PY%" goto :err_no_setup

echo ==== Gece calismasi basladi: %date% %time% ====>> %LOG%
echo Baslangic: %time%   (ayrintilar gece_gunlugu.txt dosyasinda)
echo Bu pencereyi kapatmayin, bilgisayari uykuya almayin.
echo.

echo [1/3] Yeni makalelerden veri uretimi (yaklasik 3 saat; 450 pasaj zaten var, 250 yeni)...
echo ==== [1/3] yeni makaleler %time% ====>> %LOG%
"%PY%" training\text\generate_ai_data.py --input-dir training\data\kendi_metinlerimiz --model %HEPSI% --max-passages 700 --out training\data\generated\ek_yeni.csv >> %LOG% 2>&1
echo       bitti: %time%

REM Ollama modelleri ekran kartinda kalmasin; egitim icin bellegi bosalt
ollama stop gemma3:4b >nul 2>nul
ollama stop qwen3:4b-instruct-2507-q4_K_M >nul 2>nul
REM ollama stop calismazsa Ollama modeli 5 dk sonra kendisi bosaltir; bu yuzden biraz beklenir
timeout /t 330 /nobreak >nul

echo [2/3] Model egitimi (yaklasik 1,5-2 saat)...
echo ==== [2/3] egitim %time% ====>> %LOG%
"%PY%" training\text\prepare_dataset.py --input training\data\generated\all_articles.csv training\data\generated\ek_*.csv --sabit-test training\data\generated\ek_oyku.csv >> %LOG% 2>&1
if errorlevel 1 goto :err_step
"%PY%" training\text\train_tfidf.py >> %LOG% 2>&1
"%PY%" training\text\train_transformer.py --epochs 15 >> %LOG% 2>&1
if errorlevel 1 goto :err_step
echo       bitti: %time%

echo [3/3] Test...
echo ==== [3/3] test %time% ====>> %LOG%
"%PY%" scripts\metin_test.py --demo-ornekleri >> %LOG% 2>&1
echo ==== Gece calismasi bitti: %date% %time% ====>> %LOG%
echo.
echo HEPSI BITTI: %time%   Sonuclar: reports\metin_test\test\sonuc.md
goto :end

:err_no_setup
echo [HATA] Once kurulum.bat calistirilmali.
goto :end

:err_step
echo [HATA] Bir adim basarisiz oldu. gece_gunlugu.txt dosyasinin sonuna bakin (ya da Claude'a soyleyin).
echo ==== HATA ile durdu: %time% ====>> %LOG%
goto :end

:end
pause
