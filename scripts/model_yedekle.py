"""Egitimden once mevcut BERTurk modelini yedekler (yalnizca bir kez).

Kullanim: python scripts/model_yedekle.py [etiket]
Yedek yeri: training/data/model_yedekleri/berturk_<etiket>  (git'e girmez)
Model yarida kalmis bir egitimden geliyorsa (model dosyasi metrics.json'dan yeni)
yedek alinmaz, uyari verilir.
"""
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "backend" / "models" / "text" / "berturk"
etiket = sys.argv[1] if len(sys.argv) > 1 else time.strftime("%Y%m%d-%H%M")
DST = ROOT / "training" / "data" / "model_yedekleri" / f"berturk_{etiket}"

model, metrics = SRC / "model.safetensors", SRC / "metrics.json"
if not model.exists():
    print("Yedek: mevcut BERTurk modeli yok, atlandi.")
    sys.exit(0)
if DST.exists() and (DST / "model.safetensors").exists():
    print(f"Yedek zaten var: {DST}")
    sys.exit(0)
if metrics.exists() and model.stat().st_mtime > metrics.stat().st_mtime + 60:
    print("UYARI: Mevcut model yarida kalmis bir egitimden geliyor gibi; yedek ALINMADI.")
    sys.exit(0)
if DST.exists():
    shutil.rmtree(DST)
DST.parent.mkdir(parents=True, exist_ok=True)
shutil.copytree(SRC, DST)
print(f"Yedek alindi: {DST}")
