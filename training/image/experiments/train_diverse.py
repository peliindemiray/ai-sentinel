"""Versioned preprocessing + training for the 100k AI Sentinel dataset.
Run with the existing GPU-ready venv from AI-Sentinel-Image.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter
import subprocess
import sys

BASE = Path(__file__).resolve().parent
DATA = BASE / "dataset_diverse_split"


def project_dir(path):
    if not path:
        from tkinter import Tk, filedialog
        tk = Tk()
        tk.withdraw()
        try:
            path = filedialog.askdirectory(title="Pelin'in ai-sentinel proje klasorunu sec")
        finally:
            tk.destroy()
        if not path:
            raise SystemExit("Klasor secilmedi.")
    p = Path(path).resolve()
    for candidate in (p, p/"ai-sentinel"):
        if (candidate/"training/image/train_cnn.py").exists() and (candidate/"backend/app/ml/image_cnn.py").exists():
            return candidate
    raise RuntimeError("Pelin'in proje klasoru bulunamadi.")


def patch_project(project):
    patches = json.loads((BASE/"diverse_training_patches.json").read_text(encoding="utf-8"))
    todo = []
    # Check all files before modifying any. Do not replace separately edited sources.
    for rel, item in patches.items():
        path = project/rel
        old = path.read_text(encoding="utf-8")
        new = item["new"]
        if old == new:
            continue
        if hashlib.sha256(old.encode()).hexdigest() != item["old_sha"]:
            raise RuntimeError(f"Dosya orijinal ZIP'ten farkli; uzerine yazilmadi: {path}")
        compile(new, str(path), "exec")
        todo.append((path, old, new))
    for path, old, new in todo:
        backup = path.with_name(path.name+".pre_diverse.bak")
        if backup.exists() and backup.read_text(encoding="utf-8") != old:
            raise RuntimeError(f"Farkli yedek var: {backup}")
    for path, old, new in todo:
        backup = path.with_name(path.name+".pre_diverse.bak")
        if not backup.exists():
            backup.write_text(old, encoding="utf-8")
        temp = path.with_name(path.name+".tmp")
        temp.write_text(new, encoding="utf-8")
        temp.replace(path)
        print("Updated:", path)
    print("Source compatibility checked; legacy checkpoint preprocessing preserved.")


def verify_manifest():
    with (DATA/"manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    counts = Counter((r["split"], int(r["label_id"])) for r in rows)
    expected = {(split,label):n for split,n in (("train",40000),("val",5000),("test",5000)) for label in (0,1)}
    if counts != expected:
        raise RuntimeError(f"Unexpected split counts: {counts}")
    paths = set()
    a, b = set(), set()
    raw = (BASE/"diverse_dataset_raw").resolve()
    for row in rows:
        p = (DATA/row["path"]).resolve()
        if not p.is_relative_to(raw) or not p.is_file() or p in paths:
            raise RuntimeError(f"Missing or repeated image: {p}")
        paths.add(p)
        if int(row["label_id"]) == 1:
            (b if row["split"]=="test" else a).add(row["model_name"])
    if a & b:
        raise RuntimeError("Generator name leakage between train/val and test.")
    print("Manifest: 100000 images, each split balanced.")
    print("AI model names train/val:",len(a),"test:",len(b),"overlap: 0")
    return rows


def check_backend(project, out, rows):
    import torch
    import numpy as np
    from PIL import Image
    sys.path.insert(0,str(project/"backend"))
    from app.ml.image_cnn import CnnImageModel
    model = CnnImageModel(out/"model.pt","cuda" if torch.cuda.is_available() else "cpu")
    if model.preprocess != "canonical_v1":
        raise RuntimeError("Unexpected preprocessing profile.")
    for label in (0,1):
        r=next(r for r in rows if r["split"]=="test" and int(r["label_id"])==label)
        with Image.open(DATA/r["path"]) as img:
            pred=model.analyze(img.convert("RGB"))
        probs=np.asarray(pred["probs"])
        if probs.shape!=(2,) or not np.isfinite(probs).all() or not np.isclose(probs.sum(),1):
            raise RuntimeError("Invalid output.")
        if not pred["aciklama"]["isi_haritasi"].startswith("data:image/"):
            raise RuntimeError("Invalid Grad-CAM.")
        print("Integration sample:",model.classes[label],"prediction:",model.classes[pred["target"]],"Grad-CAM OK")
    print("Backend smoke test passed. These two samples are not a performance measurement.")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--project")
    ap.add_argument("--arch", choices=("convnext_tiny","resnet50"), default="convnext_tiny")
    ap.add_argument("--epochs", type=int,default=5)
    ap.add_argument("--batch-size",type=int,default=16)
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--out",type=Path)
    ap.add_argument("--prepare-only",action="store_true")
    ap.add_argument("--verify-only",action="store_true")
    args=ap.parse_args()
    if args.epochs<1 or args.batch_size<1 or args.workers<0:
        raise ValueError("Invalid training parameters")
    rows=verify_manifest()
    project=project_dir(args.project)
    patch_project(project)
    if args.prepare_only:
        return
    out=(args.out or (BASE/"models"/f"diverse_{args.arch}")).resolve()
    if not args.verify_only:
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f"Output not empty: {out}. Use --out with a new folder; old model preserved.")
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use the existing GPU-enabled .venv.")
        print("GPU:",torch.cuda.get_device_name(0),flush=True)
        cmd=[sys.executable,"-u",str(project/"training/image/train_cnn.py"),
             "--data",str(DATA),"--arch",args.arch,"--out",str(out),
             "--epochs",str(args.epochs),"--batch-size",str(args.batch_size),
             "--workers",str(args.workers),"--preprocess","canonical_v1"]
        subprocess.run(cmd,cwd=project,check=True)
    check_backend(project,out,rows)
    print("New model:",out/"model.pt")
    print("Metrics:",out/"metrics.json")
    print("Not deployed. The pilot model in Pelin's backend is unchanged.")


if __name__=="__main__":
    main()
