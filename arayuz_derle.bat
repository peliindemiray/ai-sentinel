@echo off
setlocal
cd /d "%~dp0"
title AI Sentinel arayuz derleme
REM Arayuz (frontend\src) degistiginde yeniden derler. Sunucu kapaliyken calistirin.
where npm >nul 2>nul
if errorlevel 1 goto :err_no_node
if not exist "frontend\node_modules" goto :err_no_modules
pushd frontend
call npm run build
set RC=%errorlevel%
popd
if not "%RC%"=="0" goto :err_step
echo.
echo Bitti. Sunucuyu yeniden baslatin: demo_baslat.bat
goto :end

:err_no_node
echo [HATA] Node.js bulunamadi. nodejs.org adresinden LTS surumunu kurun.
goto :end

:err_no_modules
echo [HATA] Arayuz paketleri kurulu degil. Once kurulum.bat calistirin.
goto :end

:err_step
echo [HATA] Derleme basarisiz. Hata satirinin ekran goruntusunu gonderin.
goto :end

:end
pause
