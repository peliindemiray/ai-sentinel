"""AI Sentinel: isolated robustness experiment on the existing 100k split.
No dataset download or backend patch. Requires the existing train_diverse.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import io
import random
import sys
import time
from datetime import datetime
from pathlib import Path

# Keep all existing project/backend files unchanged.
from train_diverse import project_dir, verify_manifest, check_backend
BASE = Path(__file__).resolve().parent
_boot = argparse.ArgumentParser(add_help=False)
_boot.add_argument("--project")
_boot_args, _ = _boot.parse_known_args()
_default = BASE.parent / "AI-Sentinel-v3" / "ai-sentinel"
PROJECT = project_dir(_boot_args.project or (str(_default) if _default.is_dir() else None))
sys.path.insert(0, str(PROJECT / "training"))
import common  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageFilter, ImageOps  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from app.ml.image_arch import ARCHS, build_model, eval_transform, train_transform  # noqa: E402
from app.ml.labels import IMAGE_CLASSES  # noqa: E402
from common.calibration import fit_temperature, softmax  # noqa: E402
from common.metrics import classification_report, print_report, save_confusion_png, save_json  # noqa: E402


def limit_size(img, side):
    img = img.copy()
    img.thumbnail((side, side), Image.Resampling.LANCZOS)
    return img


def jpeg_roundtrip(img, quality):
    with io.BytesIO() as buf:
        img.save(buf, "JPEG", quality=quality, subsampling=2)
        buf.seek(0)
        with Image.open(buf) as decoded:
            return decoded.convert("RGB")


class NativeAugment:
    """Independent of class; applies to original aspect ratio BEFORE canonical_v1."""
    def __init__(self, mode, final_transform):
        self.mode = mode
        self.final_transform = final_transform

    def __call__(self, img):
        if self.mode == "jpeg512":
            img = jpeg_roundtrip(limit_size(img, 512), 70)
        elif self.mode == "crop1024":
            img = limit_size(img, 1024)
            side = min(img.size)
            img = ImageOps.fit(img, (side, side), method=Image.Resampling.LANCZOS)
        elif self.mode == "train":
            r = random.random()
            if r < 0.30:
                img = limit_size(img, random.choice((384, 512, 768, 1024)))
                img = jpeg_roundtrip(img, random.randint(60, 95))
            elif r < 0.50:
                # Crop variable margins on high-resolution images before final resize.
                w, h = img.size
                frac = random.uniform(0.72, 0.95)
                cw, ch = max(1, round(w * frac)), max(1, round(h * frac))
                x, y = random.randint(0, w-cw), random.randint(0, h-ch)
                img = img.crop((x, y, x+cw, y+ch))
                if random.random() < 0.35:
                    side = min(img.size)
                    img = ImageOps.fit(img, (side, side), method=Image.Resampling.LANCZOS)
            elif r < 0.60:
                img = limit_size(img, 1024)
                img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 0.8)))
            # Other 40% retain canonical_v1's original training path.
        return self.final_transform(img)


class ManifestDataset(Dataset):
    def __init__(self, root: Path, rows: list[dict], transform):
        self.root, self.rows, self.transform = root, rows, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        with Image.open(self.root / r["path"]) as source:
            img = source.convert("RGB")
        return self.transform(img), int(r["label_id"])


def read_manifest(root: Path) -> dict[str, list[dict]]:
    with open(root / "manifest.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["split"], []).append(r)
    return out


@torch.no_grad()
def predict_logits(model, loader, device, amp_dtype) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(x.to(device, non_blocking=True))
        logits.append(out.float().cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(logits), np.concatenate(labels)


def to_python(obj):
    """torch.load(weights_only=True) yalnız temel Python türlerini kabul eder; NumPy türlerini dönüştür."""
    if isinstance(obj, dict):
        return {str(k): to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_python(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=str(PROJECT))
    ap.add_argument("--data", default=str(BASE / "dataset_diverse_split"))
    ap.add_argument("--check-only", action="store_true", help="Validate data and preprocessing; no training")
    ap.add_argument("--stress-per-class", type=int, default=1000)
    ap.add_argument("--arch", default="convnext_tiny", choices=("convnext_tiny",))
    ap.add_argument("--out", default=None)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--preprocess", choices=["canonical_v1"], default="canonical_v1")
    ap.add_argument("--workers", type=int, choices=[0], default=0)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(args.out or BASE / "models" / "robust_convnext_tiny_v1").resolve()
    if Path(args.data).resolve() != (BASE / "dataset_diverse_split").resolve():
        raise ValueError("Use the fixed diverse dataset for a fair comparison.")
    if not 1 <= args.stress_per_class <= 5000 or min(args.epochs, args.batch_size, args.patience) < 1:
        raise ValueError("Invalid training settings.")
    if IMAGE_CLASSES != ["Real", "AI-Generated"]:
        raise RuntimeError("Unexpected class order.")
    rows = verify_manifest()
    if not args.check_only and out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output not empty: {out}. Choose a new --out.")
    # Never modify the deployed backend model.
    if not out.is_relative_to((BASE / "models").resolve()):
        raise ValueError("Output must be a new directory under AI-Sentinel-Image/models.")
    if not args.check_only and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use your existing GPU venv.")

    common.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = None
    if device.type == "cuda":
        # bf16 yalnız Ampere (RTX 30xx) ve üstünde donanımsal; GTX 16xx / RTX 20xx'te fp16 kullanılır
        amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        if vram < 6:
            print(f"UYARI: GPU belleği {vram:.1f} GB. Bellek hatası alırsanız: --batch-size 16  "
                  "(mümkünse eğitimi RTX 4070'li bilgisayarda yapın; model klasörü diğer bilgisayara kopyalanabilir)")
        torch.backends.cudnn.benchmark = True
        print(f"GPU: {torch.cuda.get_device_name(0)}  karışık hassasiyet: {amp_dtype}")
    else:
        print("UYARI: CUDA bulunamadı; CPU'da eğitim çok yavaştır.")

    root = Path(args.data)
    splits = read_manifest(root)
    print({k: len(v) for k, v in splits.items()})
    print("Preprocessing:", args.preprocess)
    mk = lambda rows, tf, shuffle: DataLoader(  # noqa: E731
        ManifestDataset(root, rows, tf), batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers,
        pin_memory=device.type == "cuda", persistent_workers=args.workers > 0,
        generator=torch.Generator().manual_seed(args.seed) if shuffle else None)
    train_tf = NativeAugment("train", train_transform(args.img_size, args.preprocess))
    eval_tf = eval_transform(args.img_size, args.preprocess)
    rng = random.Random(args.seed)
    stress_rows = []
    for label in (0, 1):
        pool = [r for r in splits["val"] if int(r["label_id"]) == label]
        stress_rows.extend(rng.sample(pool, args.stress_per_class))
    stress_loaders = {mode: mk(stress_rows, NativeAugment(mode, eval_tf), False)
                      for mode in ("jpeg512", "crop1024")}
    train_loader = mk(splits["train"], train_tf, True)
    val_loader = mk(splits["val"], eval_tf, False)
    test_loader = mk(splits["test"], eval_tf, False)
    print("Training recipe: native_robust_v1; inference: canonical_v1", flush=True)
    print("Stress validation:", len(stress_rows), "images per condition (validation only).", flush=True)
    if args.check_only:
        for label in (0, 1):
            r = next(r for r in splits["train"] if int(r["label_id"]) == label)
            with Image.open(root / r["path"]) as source:
                img = source.convert("RGB")
            for tf in (train_tf, eval_tf, NativeAugment("jpeg512", eval_tf), NativeAugment("crop1024", eval_tf)):
                x = tf(img)
                assert x.shape == (3, args.img_size, args.img_size) and torch.isfinite(x).all()
        print("CHECK OK. No model trained, written, or deployed.")
        return
    out.mkdir(parents=True, exist_ok=True)

    model = build_model(args.arch, len(IMAGE_CLASSES), pretrained=True).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total = len(train_loader) * args.epochs
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    # Sınıflar dengesizse (ör. bir üretici ayrıldıysa) ters frekans ağırlığı
    counts = np.bincount([int(r["label_id"]) for r in splits["train"]], minlength=len(IMAGE_CLASSES))
    class_w = torch.tensor(counts.sum() / (len(counts) * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    print("Eğitim sınıf sayıları:", dict(zip(IMAGE_CLASSES, counts.tolist())))
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_w)

    best_f1, best_state, best_epoch, bad, log = -1.0, None, 0, 0, []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        run_loss, n = 0.0, 0
        for step, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss = loss_fn(model(x).float(), y)
            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            sched.step()
            run_loss += loss.item()
            n += 1
            if step % 50 == 0:
                print(f"  epoch {epoch} adım {step}/{len(train_loader)} kayıp={run_loss / n:.4f}")
        vl, vy = predict_logits(model, val_loader, device, amp_dtype)
        rep = classification_report(vy, softmax(vl), IMAGE_CLASSES)
        stress_f1 = {}
        for condition, loader in stress_loaders.items():
            sl, sy = predict_logits(model, loader, device, amp_dtype)
            stress_f1[condition] = float(classification_report(sy, softmax(sl), IMAGE_CLASSES)["macro_f1"])
        selection_score = (float(rep["macro_f1"]) + sum(stress_f1.values())) / 3
        log.append({"epoch": epoch, "egitim_kaybi": run_loss / max(n, 1), "val_macro_f1": rep["macro_f1"], "val_accuracy": rep["accuracy"],
                    "val_stress_macro_f1": stress_f1, "selection_score": selection_score})
        save_json(to_python(log), out / "egitim_gunlugu.json")
        print("Validation stress F1:", stress_f1, "selection:", round(selection_score, 4), flush=True)
        print(f"Epoch {epoch}: kayıp={log[-1]['egitim_kaybi']:.4f}  val macro-F1={rep['macro_f1']:.4f}  val acc={rep['accuracy']:.4f}")
        if selection_score > best_f1:
            best_f1, best_epoch, bad = selection_score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"arch": args.arch, "classes": IMAGE_CLASSES, "img_size": args.img_size,
                        "preprocess": args.preprocess, "state_dict": best_state,
                        "temperature": 1.0, "version": "partial-uncalibrated"},
                       out / "best_partial.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print("Erken durdurma.")
                break
    minutes = (time.time() - t0) / 60

    model.load_state_dict(best_state)
    vl, vy = predict_logits(model, val_loader, device, amp_dtype)
    temperature = fit_temperature(vl, vy)
    tl, ty = predict_logits(model, test_loader, device, amp_dtype)
    rep_raw = classification_report(ty, softmax(tl, 1.0), IMAGE_CLASSES)
    rep = classification_report(ty, softmax(tl, temperature), IMAGE_CLASSES)
    pred_test = softmax(tl, temperature).argmax(1)
    # Breakdown of the fixed test split: AI recall by architecture/name, Real recall by source.
    from collections import defaultdict
    groups = defaultdict(list)
    for i, row in enumerate(splits["test"]):
        if int(row["label_id"]) == 1:
            groups[("ai_architecture", row.get("architecture", "unknown"))].append(i)
            groups[("ai_model_name", row.get("model_name", "unknown"))].append(i)
        else:
            groups[("real_source", row.get("model_name", "unknown"))].append(i)
    breakdown = {}
    for (kind, value), indices in groups.items():
        breakdown.setdefault(kind, {})[value] = {
            "n": len(indices), "recall": float((pred_test[indices] == ty[indices]).mean())}
    rep["test_breakdown"] = breakdown
    rep["preprocess"] = args.preprocess
    rep["training_recipe"] = "native_robust_v1"
    rep["best_validation_selection_score"] = best_f1
    rep["best_validation_stress_macro_f1"] = log[best_epoch-1]["val_stress_macro_f1"]
    rep["stress_validation_n_per_condition"] = len(stress_rows)
    rep.update({"ece_kalibrasyon_oncesi": rep_raw["ece"], "sicaklik": temperature, "en_iyi_epoch": best_epoch,
                "egitim_suresi_dk": round(minutes, 2)})
    if device.type == "cuda":
        rep["tepe_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    name = {"convnext_tiny": "ConvNeXt-Tiny", "resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0"}[args.arch]
    print_report(rep, "gorsel", f"{name} — TEST kümesi (T={temperature:.3f})")

    if splits.get("test_unseen"):
        ul = mk(splits["test_unseen"], eval_transform(args.img_size, args.preprocess), False)
        ulog, uy = predict_logits(model, ul, device, amp_dtype)
        pred = softmax(ulog, temperature).argmax(1)
        rep["gorulmemis_uretici_ai_recall"] = float((pred[uy == 1] == 1).mean()) if (uy == 1).any() else None
        print(f"Görülmemiş üretici AI Recall: {rep['gorulmemis_uretici_ai_recall']}")

    summary_path = root / "summary.json"
    ckpt = {
        "arch": args.arch,
        "classes": IMAGE_CLASSES,
        "img_size": args.img_size,
        "preprocess": args.preprocess,
        "state_dict": best_state,
        "temperature": float(temperature),
        "version": "robust-v1-" + datetime.now().strftime("%Y%m%d-%H%M"),
        "training_recipe": "native_robust_v1",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "hyperparams": to_python({k: v for k, v in vars(args).items() if k not in ("data", "out")}),
        "metrics": to_python({k: rep[k] for k in ("n", "accuracy", "macro_f1", "macro_precision", "macro_recall", "ece", "yanlis_alarm")}),
        "data_summary": to_python(json.loads(summary_path.read_text(encoding="utf-8")).get("kume_etiket")) if summary_path.exists() else None,
    }
    torch.save(ckpt, out / "model.pt")
    save_json(to_python(rep), out / "metrics.json")
    save_json(log, out / "egitim_gunlugu.json")
    save_confusion_png(rep, out / "confusion_matrix.png", f"{name} (test)")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5, 3.2), dpi=150)
        ax.plot([r["epoch"] for r in log], [r["egitim_kaybi"] for r in log], "o-", label="Eğitim kaybı")
        ax.plot([r["epoch"] for r in log], [r["val_macro_f1"] for r in log], "s-", label="Val macro-F1")
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "egitim_egrisi.png")
    except Exception:
        pass
    print(f"Kaydedildi: {out.resolve()}", flush=True)
    del optim, sched, model, best_state
    if device.type == "cuda":
        torch.cuda.empty_cache()
    check_backend(PROJECT, out, rows)
    print("Old models and deployed backend unchanged. New checkpoint:", out / "model.pt")


if __name__ == "__main__":  # Windows'ta DataLoader çoklu işlem için zorunlu
    main()
