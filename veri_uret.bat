@echo off
setlocal
cd /d "%~dp0"
title AI Sentinel veri uretimi
REM Klasor tasinsa da calissin diye sanal ortamin Python'u dogrudan kullanilir (activate gerekmez)
set "PY=%~dp0.venv\Scripts\python.exe"
set PYTHONUTF8=1
REM transformers 5: modelleri hizlandiran 'kernel' kodunu internetten indirmesin (Windows'ta hata veriyor)
set USE_HUB_KERNELS=NO
REM Uretici modeller - virgulle birden fazla yazilabilir, paragraflar arasinda sirayla paylastirilir.
REM Ilk 94 paragrafi gemma3:4b yazdi; kalanlar Qwen ve Gemini arasinda bolunur (dengeli dagilim).
REM   Yerel (Ollama, ucretsiz):  qwen3:4b-instruct-2507-q4_K_M  (dusunmeyen surum)
REM   Once bir kez:  ollama pull qwen3:4b-instruct-2507-q4_K_M
REM   Bulut (Google Gemini):     training\gemini_api_key.txt dosyasi varsa otomatik eklenir
set MODEL=qwen3:4b-instruct-2507-q4_K_M
if exist "training\gemini_api_key.txt" set MODEL=qwen3:4b-instruct-2507-q4_K_M,gemini:gemini-flash-latest
if exist "training\gemini_api_key.txt.txt" set MODEL=qwen3:4b-instruct-2507-q4_K_M,gemini:gemini-flash-latest
if exist "training\gemini_api_key" set MODEL=qwen3:4b-instruct-2507-q4_K_M,gemini:gemini-flash-latest
echo Kullanilacak modeller: %MODEL%
REM Uretilecek pasaj sayisi. Her pasajdan 3 ornek cikar: human, ai, hybrid
set PASAJ=300

if not exist "%PY%" goto :err_no_setup

REM Insan metni kaynagi: ilk 17 makale (training\data\dataset.csv)
set GIRDI=
if exist "training\data\dataset.csv" set GIRDI=--input training\data\dataset.csv
REM Yeni makaleler (kendi_metinlerimiz) burada KULLANILMAZ: onlar yeni_makale_veri_uret.bat ile ayri dosyaya uretilir
if "%GIRDI%"=="" goto :err_no_data

echo Ollama uygulamasinin acik oldugundan emin olun.
echo Script yarida kesilirse bu dosyayi tekrar calistirin; kaldigi yerden devam eder.
echo.
"%PY%" training\text\generate_ai_data.py %GIRDI% --model %MODEL% --max-passages %PASAJ%
goto :end

:err_no_setup
echo [HATA] Once kurulum.bat calistirilmali.
goto :end

:err_no_data
echo [HATA] Insan metni bulunamadi. training\data\dataset.csv dosyasini veya
echo        training\data\kendi_metinlerimiz klasorune .txt / .pdf dosyalari koyun.
goto :end

:end
pause
