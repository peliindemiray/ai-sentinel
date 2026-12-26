@echo off
setlocal
cd /d "%~dp0"
title AI Sentinel guncelle ve baslat
REM Tek tikla: (1) gorsel ornekleri + demo PDF, (2) arayuzu derle, (3) sunucuyu baslat.
REM Once acik olan sunucu penceresini kapatin.
set "PY=%~dp0.venv\Scripts\python.exe"
set PYTHONUTF8=1
set USE_HUB_KERNELS=NO
if not exist "%PY%" goto :err_no_setup

echo [1/3] Gorsel ornekleri ve demo PDF'i hazirlaniyor...
if exist "backend\models\image\convnext_tiny\model.pt" (
  "%PY%" scripts\gorsel_ornek_ekle.py --adet 3
  if errorlevel 1 echo [UYARI] Gorsel ornekleri guncellenemedi; devam ediliyor.
) else (
  echo [UYARI] Gorsel modeli yok; bu adim atlandi.
)
echo.

echo [2/3] Arayuz derleniyor...
where npm >nul 2>nul
if errorlevel 1 goto :err_no_node
if not exist "frontend\node_modules" goto :err_no_modules
pushd frontend
call npm run build
set RC=%errorlevel%
popd
if not "%RC%"=="0" goto :err_build
echo.

echo [3/3] Sunucu baslatiliyor...
call demo_baslat.bat
goto :eof

:err_no_setup
echo [HATA] Once kurulum.bat calistirilmali.
goto :end
:err_no_node
echo [HATA] Node.js bulunamadi.
goto :end
:err_no_modules
echo [HATA] Arayuz paketleri kurulu degil. Once kurulum.bat calistirin.
goto :end
:err_build
echo [HATA] Arayuz derlenemedi. Hata satirinin ekran goruntusunu gonderin.
goto :end
:end
pause
