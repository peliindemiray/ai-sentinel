@echo off
setlocal
cd /d "%~dp0"
title AI Sentinel cumle cumle veri uretimi
REM Klasor tasinsa da calissin diye sanal ortamin Python'u dogrudan kullanilir (activate gerekmez)
set "PY=%~dp0.venv\Scripts\python.exe"
set PYTHONUTF8=1
set USE_HUB_KERNELS=NO
REM CUMLE CUMLE yeniden yazim: her cumle ayri ayri yeniden yazilir, paragrafin yapisi korunur
REM (Oykunun uretim yontemine benzer). Ayni 17 makaleden; cikti: training\data\generated\ek_cumle.csv
REM Yerel modeller sirayla: Gemma, Qwen (Ollama). Gemini kullanilmaz: cumle basina ayri istek gunluk kotayi hemen bitirir
set MODEL=gemma3:4b,qwen3:4b-instruct-2507-q4_K_M
echo Kullanilacak modeller: %MODEL%
REM Ilk veri uretimiyle ayni 300 pasaj secilir; bunlarin ilk SINIR tanesi islenir (her biri: 1 ai + 1 hibrit)
set SINIR=100

if not exist "%PY%" goto :err_no_setup
if not exist "training\data\dataset.csv" goto :err_no_data

echo Ollama uygulamasinin acik oldugundan emin olun.
echo Yarida kesilirse bu dosyayi tekrar calistirin; kaldigi yerden devam eder.
echo.
"%PY%" training\text\generate_ai_data.py --input training\data\dataset.csv --yontem cumle --model %MODEL% --max-passages 300 --limit %SINIR%
goto :end

:err_no_setup
echo [HATA] Once kurulum.bat calistirilmali.
goto :end

:err_no_data
echo [HATA] training\data\dataset.csv bulunamadi.
goto :end

:end
pause
