@echo off
REM Veri uretimi ya da egitim ekran kartini kullanirken demoyu islemciyle (CPU) calistirir.
REM Gorsel analiz birkac saniye surer; metin aciklamasi (Integrated Gradients) daha yavas olabilir.
set AIS_DEVICE=cpu
call "%~dp0demo_baslat.bat"
