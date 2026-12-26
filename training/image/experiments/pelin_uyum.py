"""AI Sentinel: mevcut pilot veri setini Pelin'in torchvision egitimine baglar.
Windows: AI-Sentinel-Image klasorunde python pelin_uyum.py
Eski .pth, split_manifest.csv ve gorseller degistirilmez.
"""
import argparse
import csv
import io
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
LABELS = {"real": 0, "ai": 1}
SPLITS = {"train": "train", "validation": "val", "test": "test"}


def prepare_manifest(root):
    root = root.resolve()
    rows = []
    seen = set()
    counts = Counter()
    with (root / "split_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            split, label, category = r["split"], r["label"], r["category"]
            if split not in SPLITS or label not in LABELS:
                raise ValueError(f"Gecersiz satir: {r}")
            rel = Path(split) / label / category / Path(r["path"]).name
            path = (root / rel).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"Gorsel bulunamadi/gecersiz yol: {path}")
            if path in seen:
                raise ValueError(f"Tekrar eden dosya: {path}")
            seen.add(path)
            counts[(SPLITS[split], label, category)] += 1
            rows.append(dict(path=rel.as_posix(), label_id=LABELS[label],
                             split=SPLITS[split], category=category))
    categories = sorted({r["category"] for r in rows})
    if not categories:
        raise ValueError("Bos veri seti.")
    for split in SPLITS.values():
        for cat in categories:
            a, b = counts[split, "real", cat], counts[split, "ai", cat]
            if a != b or a == 0:
                raise ValueError(f"Denge hatasi: {split}/{cat}: real={a}, ai={b}")
        real = sum(counts[split, "real", cat] for cat in categories)
        ai = sum(counts[split, "ai", cat] for cat in categories)
        print(f"{split}: Real={real}, AI={ai}, toplam={real + ai}", flush=True)
    # Eski manifest degismez. Yeni manifest varsa ayni icerik disinda uzerine yazilmaz.
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=["path", "label_id", "split", "category"])
    writer.writeheader()
    writer.writerows(rows)
    payload = buf.getvalue().encode("utf-8")
    dest = root / "manifest.csv"
    if dest.exists():
        if dest.read_bytes() != payload:
            raise FileExistsError(f"Farkli manifest.csv zaten mevcut: {dest}")
    else:
        with dest.open("xb") as f:
            f.write(payload)
    print(f"Manifest hazir: {dest}", flush=True)
    return rows


def find_project(project):
    if project is None:
        from tkinter import Tk, filedialog
        win = Tk()
        win.withdraw()
        try:
            project = filedialog.askdirectory(
                title="Pelin'in ai-sentinel klasorunu sec (backend ve training iceren)")
        finally:
            win.destroy()
        if not project:
            raise SystemExit("Klasor secilmedi.")
    p = Path(project).resolve()
    # ZIP'in dis klasoru secilmisse de kabul et.
    for candidate in (p, p / "ai-sentinel"):
        if ((candidate / "training/image/train_cnn.py").is_file()
                and (candidate / "backend/app/ml/image_cnn.py").is_file()):
            return candidate
    raise ValueError("Secilen klasorde Pelin'in backend ve training dosyalari bulunamadi.")


def verify(project, root, rows, checkpoint):
    import torch
    from PIL import Image, ImageOps
    import numpy as np

    sys.path.insert(0, str(project / "backend"))
    from app.ml.image_cnn import CnnImageModel
    from app.ml.labels import IMAGE_CLASSES

    model = CnnImageModel(checkpoint, "cuda" if torch.cuda.is_available() else "cpu")
    if model.classes != IMAGE_CLASSES or model.classes != ["Real", "AI-Generated"]:
        raise ValueError(f"Sinif eslestirmesi uyumsuz: {model.classes}")
    for label in (0, 1):
        row = next(r for r in rows if r["split"] == "test" and r["label_id"] == label)
        with Image.open(root / row["path"]) as im:
            result = model.analyze(ImageOps.exif_transpose(im).convert("RGB"))
        probs = np.asarray(result["probs"])
        if (probs.shape != (2,) or not np.isfinite(probs).all()
                or not np.isclose(probs.sum(), 1.0)):
            raise ValueError("Model skorlari gecersiz.")
        cam = result["aciklama"]["isi_haritasi"]
        if not cam.startswith("data:image/"):
            raise ValueError("Grad-CAM ciktisi gecersiz.")
        print(f"Gercek etiket: {model.classes[label]} | "
              f"Tahmin: {model.classes[result['target']]} | "
              f"Real={probs[0]:.2%}, AI={probs[1]:.2%} | Grad-CAM OK")
    print("Pelin'in backend sinifi ile model yukleme, tahmin ve Grad-CAM kontrolu basarili.")
    print("Iki ornek sadece entegrasyon kontroludur, model basarisinin olcumu degildir.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", help="Pelin'in ai-sentinel klasoru")
    ap.add_argument("--data", type=Path, default=BASE / "dataset_pilot_split")
    ap.add_argument("--out", type=Path, default=BASE / "models" / "pelin_convnext_pilot")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--prepare-only", action="store_true", help="Sadece manifest olustur")
    ap.add_argument("--verify-only", action="store_true", help="Egitilmis yeni modeli yeniden kontrol et")
    ap.add_argument("--install", action="store_true", help="Kontrol edilen modeli Pelin'in backend klasorune kopyala")
    args = ap.parse_args()
    root, out = args.data.resolve(), args.out.resolve()
    rows = prepare_manifest(root)
    if args.prepare_only:
        return
    project = find_project(args.project)
    checkpoint = out / "model.pt"
    if not args.verify_only:
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f"Cikti klasoru bos degil: {out}. Yeni --out sec veya --verify-only kullan.")
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA bulunamadi. Mevcut GPU destekli .venv ile calistir.")
        cmd = [sys.executable, "-u", str(project / "training/image/train_cnn.py"),
               "--data", str(root), "--arch", "convnext_tiny", "--out", str(out),
               "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
               "--workers", str(args.workers)]
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
        print("Pelin'in orijinal egitim kodu baslatiliyor...", flush=True)
        subprocess.run(cmd, cwd=project, check=True)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    verify(project, root, rows, checkpoint)
    print(f"Yeni model: {checkpoint}")
    print(f"Test metrikleri: {out / 'metrics.json'}")
    if args.install:
        dest = project / "backend/models/image/convnext_tiny/model.pt"
        if dest.exists():
            raise FileExistsError(f"Backend'de zaten model var; uzerine yazilmadi: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with checkpoint.open("rb") as src, dest.open("xb") as target:
            shutil.copyfileobj(src, target)
        print(f"Backend model dosyasi kuruldu: {dest}")
    else:
        print("Backend'e kopyalama yapilmadi. Kurmak icin --verify-only --install kullan.")


if __name__ == "__main__":
    main()
