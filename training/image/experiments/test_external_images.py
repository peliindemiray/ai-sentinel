"""Compare the two AI Sentinel models on your own labeled, external JPEG/PNG images."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
EXTERNAL = BASE / "external_test"
MODELS = {
    "pilot": BASE / "models/pelin_convnext_pilot/model.pt",
    "diverse": BASE / "models/diverse_convnext_tiny_retry/model.pt",
    "resnet50": BASE / "models/diverse_resnet50/model.pt",
    "robust": BASE / "models/robust_convnext_tiny_v1/model.pt",
    "expanded": BASE / "models/expanded_convnext_tiny_v1/model.pt",
}
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def already_downloaded_hashes():
    seen = set()
    p = BASE/"diverse_dataset_raw/metadata.jsonl"
    if p.is_file():
        with p.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    seen.add(json.loads(line)["sha256"])
    for folder in (BASE/"balanced_dataset_raw", BASE/"dataset_raw"):
        if folder.is_dir():
            for p in folder.rglob("*"):
                if p.is_file() and len(p.stem) == 64:
                    seen.add(p.stem.lower())
    return seen


def collect_samples():
    for label in ("real", "ai"):
        (EXTERNAL/label).mkdir(parents=True, exist_ok=True)
    old_hashes = already_downloaded_hashes()
    candidates = []
    hashes = Counter()
    for label in ("real", "ai"):
        for path in sorted((EXTERNAL/label).rglob("*")):
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                digest = sha256(path)
                candidates.append((path, label, digest))
                hashes[digest] += 1
    samples = []
    repeated = set()
    for path, label, digest in candidates:
        if digest in old_hashes:
            print("Skipped: exact overlap with downloaded dataset:", path.name)
            continue
        if hashes[digest] > 1:
            if digest not in repeated:
                print("Skipped repeated external file:", path.name)
                repeated.add(digest)
            continue
        samples.append((path, label))
    counts = Counter(label for _, label in samples)
    if not counts["real"] or not counts["ai"]:
        print("Put fresh camera photos into:", EXTERNAL/"real")
        print("Put known AI-generated images into:", EXTERNAL/"ai")
        print("Add at least one JPEG/PNG to each folder and run again.")
        return []
    print("External sample counts:", dict(counts))
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", help="Pelin's ai-sentinel folder")
    ap.add_argument("--single", action="store_true", help="Select one unlabeled image")
    args = ap.parse_args()
    if args.single:
        from tkinter import Tk, filedialog
        win = Tk(); win.withdraw()
        try:
            selected = filedialog.askopenfilename(title="JPEG veya PNG gorsel sec",
                filetypes=[("Images","*.jpg *.jpeg *.png")])
        finally:
            win.destroy()
        if not selected:
            return
        samples = [(Path(selected),None)]
    else:
        samples = collect_samples()
        if not samples:
            return
    from train_diverse import project_dir
    project = project_dir(args.project)
    sys.path.insert(0,str(project/"backend"))
    import torch
    import numpy as np
    from PIL import Image
    from app.ml.image_cnn import CnnImageModel
    from app.ml.labels import softmax
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = []
    for name, path in MODELS.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        model = CnnImageModel(path,device)
        if name == "diverse" and model.preprocess != "canonical_v1":
            raise RuntimeError("Unexpected diverse model preprocessing profile")
        for img_path, actual in samples:
            try:
                with Image.open(img_path) as im:
                    tensor=model.transform(im.convert("RGB")).unsqueeze(0).to(device)
                with torch.inference_mode():
                    logits=model.model(tensor)[0].float().cpu().numpy()
                probs=softmax(logits,model.temperature)
                scores=dict(zip(model.classes,map(float,probs)))
                prediction="ai" if scores["AI-Generated"]>scores["Real"] else "real"
                print(f"{name:8} {img_path.name} | Real={scores['Real']:.2%} AI={scores['AI-Generated']:.2%} prediction={prediction}")
                results.append(dict(model=name, image=str(img_path), actual=actual or "",
                    prediction=prediction, real_score=scores["Real"], ai_score=scores["AI-Generated"],
                    correct="" if actual is None else int(actual==prediction)))
            except Exception as exc:
                print("Analysis error:",img_path,exc)
                results.append(dict(model=name,image=str(img_path),actual=actual or "",prediction="ERROR",
                                    real_score="",ai_score="",correct=""))
        del model
        if device=="cuda":
            torch.cuda.empty_cache()
    out=BASE/"results"
    out.mkdir(exist_ok=True)
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path=out/f"external_comparison_{stamp}.csv"
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["model","image","actual","prediction","real_score","ai_score","correct"])
        writer.writeheader(); writer.writerows(results)
    if not args.single:
        for name in MODELS:
            selected=[r for r in results if r["model"]==name]
            errors=sum(r["prediction"]=="ERROR" for r in selected)
            correct=sum(r["correct"]==1 for r in selected)
            print(f"{name}: {correct}/{len(selected)} correct, {errors} processing errors")
            for actual in ("real","ai"):
                subset=[r for r in selected if r["actual"]==actual]
                print(actual, f"{sum(r['correct']==1 for r in subset)}/{len(subset)} correct")
    print("CSV:",path)
    print("Small external samples are exploratory, not a general population accuracy estimate.")


if __name__=="__main__":
    main()
