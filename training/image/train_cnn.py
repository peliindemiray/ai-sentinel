"""
Görsel modeli ince ayarı: Real / AI-Generated (SRS 2.3, EK B.1).
ImageNet ön eğitimli ağırlıklarla başlanır (transfer öğrenme), son katman 2 sınıfa değiştirilir.

Kullanım:
    python training/image/train_cnn.py                       # ConvNeXt-Tiny (başlangıç modeli)
    python training/image/train_cnn.py --arch resnet50        # referans model
    python training/image/train_cnn.py --arch efficientnet_b0 # hafif alternatif
Bellek yetmezse: --batch-size 16

Çıktı: backend/models/image/<arch>/model.pt, metrics.json, confusion_matrix.png, egitim_egrisi.png
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from app.ml.image_arch import ARCHS, build_model, eval_transform, train_transform  # noqa: E402
from app.ml.labels import IMAGE_CLASSES  # noqa: E402
from common.calibration import fit_temperature, softmax  # noqa: E402
from common.metrics import classification_report, print_report, save_confusion_png, save_json  # noqa: E402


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
    with open(root / "manifest.csv", encoding="utf-8") as f:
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
    ap.add_argument("--data", default=str(common.DATA_DIR / "images"))
    ap.add_argument("--arch", default="convnext_tiny", choices=ARCHS)
    ap.add_argument("--out", default=None)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--preprocess", choices=["legacy_v1", "canonical_v1"], default="legacy_v1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(args.out or common.MODELS_DIR / "image" / args.arch)
    out.mkdir(parents=True, exist_ok=True)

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
    train_loader = mk(splits["train"], train_transform(args.img_size, args.preprocess), True)
    val_loader = mk(splits["val"], eval_transform(args.img_size, args.preprocess), False)
    test_loader = mk(splits["test"], eval_transform(args.img_size, args.preprocess), False)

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
        log.append({"epoch": epoch, "egitim_kaybi": run_loss / max(n, 1), "val_macro_f1": rep["macro_f1"], "val_accuracy": rep["accuracy"]})
        print(f"Epoch {epoch}: kayıp={log[-1]['egitim_kaybi']:.4f}  val macro-F1={rep['macro_f1']:.4f}  val acc={rep['accuracy']:.4f}")
        if rep["macro_f1"] > best_f1:
            best_f1, best_epoch, bad = rep["macro_f1"], epoch, 0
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
        "version": ("diverse-" if args.preprocess == "canonical_v1" else "pilot-") + datetime.now().strftime("%Y%m%d-%H%M"),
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
    print(f"Kaydedildi: {out.resolve()}")


if __name__ == "__main__":  # Windows'ta DataLoader çoklu işlem için zorunlu
    main()
