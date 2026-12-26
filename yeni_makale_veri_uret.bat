@echo off
setlocal
cd /d "%~dp0"
title AI Sentinel yeni makalelerden veri uretimi
REM Klasor tasinsa da calissin diye sanal ortamin Python'u dogrudan kullanilir (activate gerekmez)
set "PY=%~dp0.venv\Scripts\python.exe"
set PYTHONUTF8=1
set USE_HUB_KERNELS=NO
REM training\data\kendi_metinlerimiz klasorune koydugunuz YENI makalelerden (PDF/TXT) veri uretir.
REM Cikti ayri dosyaya yazilir: training\data\generated\ek_yeni.csv (egitimde otomatik kullanilir).
REM Pasajlar makaleler arasinda esit dagitilir; PASAJ toplam ust sinirdir.
set MODEL=gemma3:4b,qwen3:4b-instruct-2507-q4_K_M
if exist "training\gemini_api_key.txt" set MODEL=gemma3:4b,qwen3:4b-instruct-2507-q4_K_M,gemini:gemini-flash-latest
echo Kullanilacak modeller: %MODEL%
set PASAJ=1150

if not exist "%PY%" goto :err_no_setup
"%PY%" -c "import pathlib,sys; d=pathlib.Path(r'training\data\kendi_metinlerimiz'); sys.exit(0 if any(p.suffix.lower() in ('.pdf','.txt') and p.stem.upper()!='BENIOKU' for p in d.glob('*')) else 1)"
if errorlevel 1 goto :err_no_data

echo Ollama uygulamasinin acik oldugundan emin olun.
echo Yarida kesilirse bu dosyayi tekrar calistirin; kaldigi yerden devam eder.
echo.
"%PY%" training\text\generate_ai_data.py --input-dir training\data\kendi_metinlerimiz --model %MODEL% --max-passages %PASAJ% --out training\data\generated\ek_yeni.csv
goto :end

:err_no_setup
echo [HATA] Once kurulum.bat calistirilmali.
goto :end

:err_no_data
echo [HATA] training\data\kendi_metinlerimiz klasorunde makale (PDF/TXT) yok.
echo        DergiPark'tan indirdiginiz makale PDF'lerini bu klasore koyun.
goto :end

:end
pause
