@echo off
setlocal
cd /d "%~dp0"
title AI Sentinel - 5000 paragraf (pencereyi kapatmayin)
REM Hedef: veri setini ~5000 paragrafa cikarmak, sonra egitmek ve test etmek.
REM   1) yeni makalelerden veri: 1150 pasaja kadar (450 zaten var, ~700 yeni; yapilanlar atlanir)
REM   2) egitim  3) test        Ayrintilar ve ilerleme: veri_5bin_gunlugu.txt
REM Yarida kalirsa (kapatma, elektrik vb.) ayni dosyayi tekrar calistirin; biten paragraflar atlanir.
set "PY=%~dp0.venv\Scripts\python.exe"
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
set USE_HUB_KERNELS=NO
set LOG=veri_5bin_gunlugu.txt
set YEREL=gemma3:4b,qwen3:4b-instruct-2507-q4_K_M
set HEPSI=%YEREL%
if exist "training\gemini_api_key.txt" set HEPSI=%YEREL%,gemini:gemini-flash-latest
if not exist "%PY%" goto :err_no_setup

REM --- Ollama acik mi? (gecen sefer kapali oldugu icin veri uretilmemisti) ---
ollama list >nul 2>nul
if not errorlevel 1 goto :ollama_ok
echo Ollama kapali gorunuyor, baslatiliyor...
start "" /min ollama serve
timeout /t 15 /nobreak >nul
ollama list >nul 2>nul
if errorlevel 1 goto :err_ollama
:ollama_ok

echo ==== 5000 paragraf calismasi basladi: %date% %time% ====>> %LOG%
echo Baslangic: %time%
echo Bu pencere donmus gibi gorunebilir; ilerleme %LOG% dosyasinda.
echo Pencereyi kapatmayin, bilgisayari uykuya almayin, havalandirmayi acik tutun.
echo.

echo [1/3] Yeni makalelerden veri uretimi (yaklasik 9-10 saat; ~700 yeni paragraf)...
echo ==== [1/3] yeni makaleler %time% ====>> %LOG%
"%PY%" training\text\generate_ai_data.py --input-dir training\data\kendi_metinlerimiz --model %HEPSI% --max-passages 1150 --out training\data\generated\ek_yeni.csv >> %LOG% 2>&1
if errorlevel 1 goto :err_step
echo       bitti: %time%

REM Ollama modelleri ekran kartinda kalmasin; egitim icin bellegi bosalt
ollama stop gemma3:4b >nul 2>nul
ollama stop qwen3:4b-instruct-2507-q4_K_M >nul 2>nul
timeout /t 330 /nobreak >nul

echo [2/3] Model egitimi (yaklasik 2,5-3,5 saat)...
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
echo ==== 5000 paragraf calismasi bitti: %date% %time% ====>> %LOG%
echo.
echo HEPSI BITTI: %time%   Sonuclar: reports\metin_test\test\sonuc.md
goto :end

:err_no_setup
echo [HATA] Once kurulum.bat calistirilmali.
goto :end

:err_ollama
echo [HATA] Ollama baslatilamadi. Baslat menusunden Ollama uygulamasini acip bu dosyayi tekrar calistirin.
goto :end

:err_step
echo [HATA] Bir adim basarisiz oldu. %LOG% dosyasinin sonuna bakin (ya da Claude'a soyleyin).
echo ==== HATA ile durdu: %time% ====>> %LOG%
goto :end

:end
pause
