@echo off
setlocal
cd /d "%~dp0"
title AI Sentinel - metin modeli karsilastirmasi (pencereyi kapatmayin)
REM Midterm planindaki metin modeli karsilastirmasi: BERTurk - XLM-RoBERTa - DistilBERTurk.
REM Urundeki BERTurk modeline ve veri bolmelerine DOKUNMAZ. Yeni modeller training\data\karsilastirma\ altina kaydedilir.
REM Sure: yaklasik 3-4 saat (en kotu durumda 6 saat). Yarida kalirsa ayni dosyayi yeniden calistirin; biten model atlanir.
set "PY=%~dp0.venv\Scripts\python.exe"
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
set USE_HUB_KERNELS=NO
set LOG=karsilastirma_gunlugu.txt
set "OUT=training\data\karsilastirma"
if not exist "%PY%" goto :err_no_setup
if not exist "training\data\text\train.csv" goto :err_no_data
if not exist "backend\models\text\berturk\config.json" goto :err_no_model

REM Ollama modelleri ekran kartinda kalmasin
ollama stop gemma3:4b >nul 2>nul
ollama stop qwen3:4b-instruct-2507-q4_K_M >nul 2>nul

echo ==== karsilastirma basladi: %date% %time% ====>> %LOG%
echo Baslangic: %time%
echo Pencereyi kapatmayin, bilgisayari uykuya almayin, sarj aletini takili tutun.
echo Ilerleme: %LOG%
echo.

echo [1/3] DistilBERTurk egitimi - yaklasik 1 saat
if exist "%OUT%\distilberturk\metrics.json" goto :distil_done
echo ==== [1/3] DistilBERTurk %time% ====>> %LOG%
"%PY%" training\text\train_transformer.py --model dbmdz/distilbert-base-turkish-cased --out "%OUT%\distilberturk" --epochs 15 >> %LOG% 2>&1
if errorlevel 1 goto :err_step
:distil_done
echo       bitti: %time%

echo [2/3] XLM-RoBERTa egitimi - yaklasik 2-3 saat
if exist "%OUT%\xlmr\metrics.json" goto :xlmr_done
echo ==== [2/3] XLM-RoBERTa %time% ====>> %LOG%
"%PY%" training\text\train_transformer.py --model xlm-roberta-base --freeze-embeddings --out "%OUT%\xlmr" --epochs 15 >> %LOG% 2>&1
if not errorlevel 1 goto :xlmr_done
echo       Bellek yetmemis olabilir; daha kucuk adimla yeniden deneniyor...
echo ==== XLM-RoBERTa yeniden deneme, batch 2 %time% ====>> %LOG%
"%PY%" training\text\train_transformer.py --model xlm-roberta-base --freeze-embeddings --batch-size 2 --grad-accum 8 --out "%OUT%\xlmr" --epochs 15 >> %LOG% 2>&1
if errorlevel 1 goto :err_step
:xlmr_done
echo       bitti: %time%

echo [3/3] Karsilastirma testi...
echo ==== [3/3] test %time% ====>> %LOG%
"%PY%" scripts\model_karsilastir.py >> %LOG% 2>&1
if errorlevel 1 goto :err_step
echo ==== karsilastirma bitti: %date% %time% ====>> %LOG%
echo.
echo HEPSI BITTI: %time%   Sonuclar: reports\model_karsilastirma\sonuc.md
goto :end

:err_no_setup
echo [HATA] Once kurulum.bat calistirilmali.
goto :end

:err_no_data
echo [HATA] training\data\text\train.csv yok. Veri bolmeleri bulunamadi.
goto :end

:err_no_model
echo [HATA] Urundeki BERTurk modeli bulunamadi: backend\models\text\berturk
goto :end

:err_step
echo [HATA] Bir adim basarisiz oldu. %LOG% dosyasinin sonuna bakin (ya da Claude'a soyleyin).
echo ==== HATA ile durdu: %time% ====>> %LOG%
goto :end

:end
pause
