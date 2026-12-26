@echo off
setlocal
cd /d "%~dp0"
title AI Sentinel kurulum
REM Klasor tasinsa da calissin diye sanal ortamin Python'u dogrudan kullanilir (activate gerekmez)
set "PY=%~dp0.venv\Scripts\python.exe"
set PYTHONUTF8=1
REM transformers 5: modelleri hizlandiran 'kernel' kodunu internetten indirmesin (Windows'ta hata veriyor)
set USE_HUB_KERNELS=NO
echo ============================================
echo   AI Sentinel - kurulum (bir kez calistirin)
echo ============================================
echo.

REM Zip tamamen cikarilmis mi? Zip penceresinden acilan .bat yalniz gecici klasore cikar.
if not exist "backend\requirements.txt" goto :err_not_extracted

REM 0) Python - python.org surumu, "py" baslaticisi ile
where py >nul 2>nul
if errorlevel 1 goto :err_no_python

REM 1) Sanal ortam
if exist "%PY%" goto :venv_ready
echo [1/5] Sanal ortam olusturuluyor...
py -3.12 -m venv .venv >nul 2>nul
if not exist "%PY%" py -3.11 -m venv .venv
if not exist "%PY%" goto :err_no_venv
:venv_ready
"%PY%" --version
"%PY%" -m pip install --upgrade pip --quiet

REM 2) PyTorch - GPU surumu
"%PY%" -c "import torch" >nul 2>nul
if not errorlevel 1 goto :torch_ready
echo.
echo [2/5] PyTorch CUDA surumu kuruluyor. Birkac GB indirir, 5-15 dk surebilir...
"%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto :err_torch
:torch_ready
"%PY%" -c "import torch; ok=torch.cuda.is_available(); print('CUDA:', ok, '-', torch.cuda.get_device_name(0) if ok else 'GPU bulunamadi, CPU kullanilacak')"
"%PY%" -c "import torch; t=torch.ones(64, device='cuda') * 2; print('GPU testi: OK,', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), 'GB bellek')" 2>nul || echo [UYARI] GPU uzerinde islem calismadi; CPU kullanilacak.

REM 3) Diger Python paketleri
echo.
echo [3/5] Python paketleri kuruluyor...
"%PY%" -m pip install -r backend\requirements.txt -r training\requirements-train.txt
if errorlevel 1 goto :err_pip

REM 4) Arayuz - Node.js
echo.
where npm >nul 2>nul
if errorlevel 1 goto :warn_no_node
echo [4/5] Arayuz paketleri kuruluyor ve derleniyor...
pushd frontend
call npm install
call npm run build
popd
goto :run_tests

:warn_no_node
echo [UYARI] Node.js bulunamadi. nodejs.org adresinden LTS surumunu kurun,
echo         sonra bu dosyayi tekrar calistirin. Arayuz bu adim olmadan acilmaz.

:run_tests
REM 5) Birim testleri
echo.
echo [5/5] Birim testleri calistiriliyor...
pushd backend
"%PY%" -m pytest -q
popd
echo.
echo ============================================
echo   Kurulum bitti. Sunucuyu baslatmak icin: demo_baslat.bat
echo   Modelleri egitmek icin: README.md Bolum 2 ve 3
echo ============================================
goto :end

:err_not_extracted
echo [HATA] Proje dosyalari bulunamadi. Zip dosyasini once TAMAMEN cikarin:
echo   Zip'e sag tiklayin - "Tumunu ayikla" - cikan klasordeki kurulum.bat'i calistirin.
goto :end

:err_no_python
echo [HATA] Python kurulu degil.
echo   1. https://www.python.org/downloads/ adresinden Python 3.12 indirin.
echo   2. Kurulumun ILK ekraninda "Add python.exe to PATH" kutusunu isaretleyin.
echo   3. "Install Now" ile kurun, sonra bu dosyayi tekrar cift tiklayin.
echo   Not: Microsoft Store'daki Python'u KULLANMAYIN.
goto :end

:err_no_venv
echo [HATA] Sanal ortam olusturulamadi. Python 3.11 veya 3.12 kurulu olmali.
echo        Yuklu surumleri gormek icin bir terminalde:  py --list
goto :end

:err_torch
echo [HATA] PyTorch kurulamadi. https://pytorch.org/get-started/locally adresinde
echo        Windows + Pip + Python + CUDA secip verilen komutu calistirin.
goto :end

:err_pip
echo [HATA] Paket kurulumu basarisiz. Yukaridaki kirmizi hata satirini gonderin.
goto :end

:end
echo.
pause
