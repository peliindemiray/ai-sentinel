"""
200K karşılaştırmalı görsel eğitimi: Real / AI-Generated; validation loss ile dinamik erken durdurma.
Orijinal train_cnn.py korunur; bu dosya aynı training/image klasörüne yerleştirilir.
Yeni ve boş --out zorunludur. --check-only sadece manifest denetimi yapar.
ImageNet ön eğitimli ağırlıklarla başlanır (transfer öğrenme), son katman 2 sınıfa değiştirilir.

Kullanım (AI-Sentinel-Image klasöründen, script kendi proje klasöründeyken):
    python <script> --data dataset_expanded_split --check-only
    python <script> --data dataset_expanded_split --arch convnext_tiny --out models/earlystop_convnext_tiny_v2 --batch-size 16 --workers 0
Diğer mimariler: resnet50, efficientnet_b0, densenet121 (deneysel).
Her mimari için ayrı, yeni çıktı klasörü kullanın. Varsayılan olarak sabit epoch sınırı yoktur.
--patience 3 --min-delta 0.0001: üç ardışık epoch anlamlı iyileşme olmazsa durur.
İstenirse --max-epochs ile yalnızca güvenlik sınırı eklenebilir.
Çıktı: model.pt, metrics.json, egitim_gunlugu.json, egitim_egrisi.png, dataset_audit.json, training_config.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
from collections import Counter
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

# Önceki proje yapısı ve Downloads üzerinden çalıştırma desteklenir.
_candidates = []
if os.environ.get("AI_SENTINEL_TRAINING_DIR"):
    _candidates.append(Path(os.environ["AI_SENTINEL_TRAINING_DIR"]))
for _base in (Path(__file__).resolve().parent, Path.cwd()):
    for _parent in (_base, *_base.parents):
        _candidates.extend((_parent, _parent / "training", _parent / "ai-sentinel" / "training"))
_candidates.extend((
    Path.home() / "Desktop" / "AI-Sentinel-v3" / "ai-sentinel" / "training",
    Path.home() / "Desktop" / "AI-Sentinel-Git" / "training",
))
for _path in _candidates:
    if (_path / "common" / "__init__.py").is_file() and (_path.parent / "backend" / "app" / "ml" / "image_arch.py").is_file():
        sys.path.insert(0, str(_path))
        break
import common  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from app.ml.image_arch import ARCHS, build_model, eval_transform, train_transform  # noqa: E402
from app.ml.labels import IMAGE_CLASSES  # noqa: E402
from common.calibration import fit_temperature, softmax  # noqa: E402
from common.metrics import classification_report, print_report, save_confusion_png, save_json  # noqa: E402

EXPERIMENT_ARCHS = tuple(dict.fromkeys((*ARCHS, "densenet121")))
ARCH_NAMES = {"convnext_tiny": "ConvNeXt-Tiny", "resnet50": "ResNet-50",
              "efficientnet_b0": "EfficientNet-B0", "densenet121": "DenseNet-121"}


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
    with open(root / "manifest.csv", encoding="utf-8-sig", newline="") as f:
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


def audit_manifest(root: Path, splits: dict, verify_files: bool = False) -> dict:
    """Kontrollü 200K deneyi: eşit sınıflar, ayrık yollar, hash ve üretici adları."""
    expected = {"train": 90000, "val": 5000, "test": 5000}
    counts = {}
    seen_paths, seen_hashes = set(), set()
    generators = {"train": set(), "val": set(), "test": set()}
    for split, n_per_class in expected.items():
        if split not in splits:
            raise ValueError(f"Eksik veri kümesi: {split}")
        counts[split] = Counter(int(row["label_id"]) for row in splits[split])
        if counts[split] != Counter({0: n_per_class, 1: n_per_class}):
            raise ValueError(f"{split}: beklenen dengeli dağılım 0={n_per_class}, 1={n_per_class}; bulunan {counts[split]}")
        for r in splits[split]:
            p = os.path.normcase(os.path.abspath(root / r["path"]))
            if p in seen_paths:
                raise ValueError(f"Manifestte tekrarlanan görsel yolu: {p}")
            seen_paths.add(p)
            if verify_files and not Path(p).is_file():
                raise FileNotFoundError(p)
            h = r.get("sha256", "").strip().lower()
            if h:
                if h in seen_hashes:
                    raise ValueError(f"Manifestte tekrarlanan SHA-256: {h}")
                seen_hashes.add(h)
            if int(r["label_id"]) == 1:
                name = r.get("model_name", "").strip().casefold()
                if not name:
                    raise ValueError(f"AI üretici adı eksik: {r['path']}")
                generators[split].add(name)
    overlap = (generators["train"] | generators["val"]) & generators["test"]
    if overlap:
        raise ValueError(f"Train/val ile test arasındaki üretici adı kesişimi: {sorted(overlap)[:10]}")
    audit = {
        "counts": {split: {IMAGE_CLASSES[k]: v for k, v in sorted(c.items())} for split, c in counts.items()},
        "manifest_sha256": hashlib.sha256((root / "manifest.csv").read_bytes()).hexdigest(),
        "distinct_paths": len(seen_paths),
        "hash_entries_checked": len(seen_hashes),
        "ai_generator_names": {k: len(v) for k, v in generators.items()},
        "heldout_generator_name_overlap": len(overlap),
        "files_verified": verify_files,
        "note": "SHA-256 alanı mevcutsa manifest değerleri denetlenir; görseller yeniden hashlenmez. Üretici adı ayrılığı, mimari ailesi ayrılığı veya bütün yakın kopyaların yokluğu anlamına gelmez.",
    }
    return audit


def experiment_model(arch: str):
    if arch != "densenet121":
        return build_model(arch, len(IMAGE_CLASSES), pretrained=True)
    # Yalnız karşılaştırma deneyi; mevcut backend DenseNet'i henüz desteklemeyebilir.
    from torchvision.models import densenet121, DenseNet121_Weights
    model = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
    model.classifier = torch.nn.Linear(model.classifier.in_features, len(IMAGE_CLASSES))
    return model


def atomic_json(obj, path: Path):
    temp = path.with_suffix(path.suffix + ".tmp")
    save_json(to_python(obj), temp)
    temp.replace(path)


class LossEarlyStopping:
    """En düşük gerçek loss'u kaydet; anlamlı iyileşme yoksa sabır sayacını artır."""
    def __init__(self, patience: int = 3, min_delta: float = 0.0001):
        if patience < 1 or not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("Geçersiz patience/min_delta")
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = math.inf
        self.reference_loss = math.inf
        self.best_epoch = 0
        self.bad_epochs = 0

    def update(self, loss: float, epoch: int) -> tuple[bool, bool]:
        if not math.isfinite(loss):
            raise FloatingPointError("Sonlu olmayan validation loss")
        new_best = loss < self.best_loss
        if new_best:
            self.best_loss, self.best_epoch = loss, epoch
        if loss < self.reference_loss - self.min_delta:
            self.reference_loss = loss
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return new_best, self.bad_epochs >= self.patience


def draw_curves(log, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    epochs = [r["epoch"] for r in log]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), dpi=160)
    ax[0].plot(epochs, [r["egitim_kaybi"] for r in log], "o-", label="Train loss")
    ax[0].plot(epochs, [r["val_loss"] for r in log], "s-", label="Validation loss")
    ax[0].set_ylabel("Cross-entropy loss")
    ax[1].plot(epochs, [r["train_accuracy"] for r in log], "o-", label="Train accuracy (online)")
    ax[1].plot(epochs, [r["val_accuracy"] for r in log], "s-", label="Validation accuracy")
    ax[1].plot(epochs, [r["val_macro_f1"] for r in log], "^-", label="Validation Macro-F1")
    ax[1].set_ylabel("Skor")
    best_epoch = min(log, key=lambda r: r["val_loss"])["epoch"]
    for a in ax:
        a.axvline(best_epoch, color="gray", linestyle="--", label=f"Best val loss: epoch {best_epoch}")
        a.set_xlabel("Epoch")
        spacing = max(1, math.ceil(len(epochs) / 12))
        a.set_xticks(sorted(set(epochs[::spacing] + [epochs[-1]])))
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    tmp = out / "egitim_egrisi.tmp.png"
    fig.savefig(tmp)
    plt.close(fig)
    tmp.replace(out / "egitim_egrisi.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(common.DATA_DIR / "images"))
    ap.add_argument("--arch", default="convnext_tiny", choices=EXPERIMENT_ARCHS)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-epochs", "--epochs", dest="max_epochs", type=int, default=None,
                    help="İsteğe bağlı güvenlik sınırı; varsayılan: sınır yok")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--preprocess", choices=["legacy_v1", "canonical_v1"], default="canonical_v1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--min-delta", type=float, default=0.0001)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--check-only", action="store_true", help="Veri kümesini kontrol et, eğitim başlatma")
    args = ap.parse_args()
    if ((args.max_epochs is not None and args.max_epochs < 1) or args.batch_size < 1
            or args.workers < 0 or args.patience < 1 or not math.isfinite(args.min_delta)
            or args.min_delta < 0 or args.lr <= 0 or args.weight_decay < 0):
        ap.error("Geçersiz eğitim parametreleri.")
    root = Path(args.data).resolve()
    splits = read_manifest(root)
    audit = audit_manifest(root, splits, verify_files=args.check_only)
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
    if args.check_only:
        print("CHECK OK. Eğitim başlatılmadı, dosyalar değiştirilmedi.")
        return
    if not args.out:
        ap.error("Eski modelleri korumak için yeni bir --out klasörü açıkça belirtin.")
    out = Path(args.out).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Çıktı klasörü boş değil: {out}. Yeni klasör seçin.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA bulunamadı. RTX 4070 SUPER için mevcut GPU destekli .venv ortamını kullanın.")
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(audit, out / "dataset_audit.json")
    atomic_json({"args": vars(args), "torch_version": str(torch.__version__),
                 "selection": "En düşük calibration öncesi validation loss; eşitlikte önceki epoch",
                 "early_stopping": {"monitor": "val_loss", "mode": "min", "patience": args.patience,
                                    "min_delta": args.min_delta, "max_epochs": args.max_epochs},
                 "lr_schedule": "İlk epoch'un %30'u warmup; ardından sabit LR (toplam epoch sayısından bağımsız)",
                 "train_accuracy": "Online, eğitim augmentasyonları ve güncellenen ağırlıklarla",
                 "val_loss": "Kalibrasyon öncesi, train ile aynı ağırlıklı cross-entropy",
                 "test_usage": "Test yalnız en iyi val checkpoint seçildikten sonra; sabit test önceki deneylerde de kullanılmıştır."},
                out / "training_config.json")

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

    print({k: len(v) for k, v in splits.items()})
    print("Preprocessing:", args.preprocess)
    mk = lambda rows, tf, shuffle: DataLoader(  # noqa: E731
        ManifestDataset(root, rows, tf), batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers,
        pin_memory=device.type == "cuda", persistent_workers=args.workers > 0,
        generator=torch.Generator().manual_seed(args.seed) if shuffle else None)
    train_loader = mk(splits["train"], train_transform(args.img_size, args.preprocess), True)
    val_loader = mk(splits["val"], eval_transform(args.img_size, args.preprocess), False)
    test_loader = mk(splits["test"], eval_transform(args.img_size, args.preprocess), False)

    model = experiment_model(args.arch).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # Eski 6-epoch cosine planı sabit eğitim ufku gerektiriyordu.
    # Yaklaşık aynı warmup (0,30 epoch), ardından sabit LR; bitiş validation loss ile.
    warm = max(1, int(0.30 * len(train_loader)))
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lambda s: min(1.0, (s + 1) / warm))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    # Sınıflar dengesizse (ör. bir üretici ayrıldıysa) ters frekans ağırlığı
    counts = np.bincount([int(r["label_id"]) for r in splits["train"]], minlength=len(IMAGE_CLASSES))
    class_w = torch.tensor(counts.sum() / (len(counts) * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    print("Eğitim sınıf sayıları:", dict(zip(IMAGE_CLASSES, counts.tolist())))
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_w)
    val_loss_fn = torch.nn.CrossEntropyLoss(weight=class_w.detach().cpu())

    stopper = LossEarlyStopping(args.patience, args.min_delta)
    best_state, log = None, []
    stop_reason = None
    epoch = 0
    print(f"Early stopping: val_loss, patience={args.patience}, min_delta={args.min_delta}, "
          f"max_epochs={args.max_epochs if args.max_epochs is not None else 'yok'}", flush=True)
    t0 = time.time()
    while args.max_epochs is None or epoch < args.max_epochs:
        epoch += 1
        model.train()
        loss_sum, weight_sum, correct, n = 0.0, 0.0, 0, 0
        epoch_t0 = time.time()
        for step, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(x).float()
                loss = loss_fn(logits, y)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Sonlu olmayan loss: epoch={epoch}, step={step}")
            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            sched.step()
            batch_weight = float(class_w[y].sum().item())
            loss_sum += loss.item() * batch_weight
            weight_sum += batch_weight
            correct += int((logits.detach().argmax(1) == y).sum().item())
            n += int(y.numel())
            if step % 50 == 0:
                print(f"  epoch {epoch} adım {step}/{len(train_loader)} loss={loss_sum / weight_sum:.4f} train acc={correct / n:.4f}", flush=True)
        vl, vy = predict_logits(model, val_loader, device, amp_dtype)
        rep = classification_report(vy, softmax(vl), IMAGE_CLASSES)
        val_loss = float(val_loss_fn(torch.from_numpy(vl), torch.from_numpy(vy).long()).item())
        if not math.isfinite(val_loss):
            raise FloatingPointError(f"Sonlu olmayan validation loss: epoch={epoch}")
        record = {"epoch": epoch, "egitim_kaybi": loss_sum / weight_sum,
                  "train_accuracy": correct / n, "val_loss": val_loss,
                  "val_macro_f1": float(rep["macro_f1"]), "val_accuracy": float(rep["accuracy"]),
                  "lr": float(optim.param_groups[0]["lr"]),
                  "epoch_suresi_dk": round((time.time() - epoch_t0) / 60, 2)}
        new_best, should_stop = stopper.update(val_loss, epoch)
        record.update({"best_val_loss": stopper.best_loss, "best_epoch_so_far": stopper.best_epoch,
                       "epochs_without_significant_improvement": stopper.bad_epochs})
        log.append(record)
        atomic_json(log, out / "egitim_gunlugu.json")
        try:
            draw_curves(log, out)
        except Exception as exc:
            print(f"Grafik uyarısı: {exc}", flush=True)
        print(f"Epoch {epoch}: train loss={record['egitim_kaybi']:.4f}  val loss={val_loss:.4f}  "
              f"train acc={record['train_accuracy']:.4f}  val acc={record['val_accuracy']:.4f}  "
              f"val macro-F1={record['val_macro_f1']:.4f}", flush=True)
        if new_best:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"arch": args.arch, "classes": IMAGE_CLASSES, "img_size": args.img_size,
                        "preprocess": args.preprocess, "state_dict": best_state,
                        "temperature": 1.0, "version": "partial-uncalibrated"},
                       out / "best_partial.pt")
        print(f"  En iyi val loss={stopper.best_loss:.6f} (epoch {stopper.best_epoch}); "
              f"anlamlı iyileşme olmayan epoch: {stopper.bad_epochs}/{args.patience}", flush=True)
        if should_stop:
            stop_reason = "validation_loss_plateau"
            print("Erken durdurma: validation loss anlamlı biçimde iyileşmiyor.", flush=True)
            break
    if stop_reason is None:
        stop_reason = "max_epochs"
        print("İsteğe bağlı güvenlik sınırına ulaşıldı.", flush=True)
    best_epoch = stopper.best_epoch
    print(f"Seçilen checkpoint: epoch {best_epoch}; en düşük val loss={stopper.best_loss:.6f}; "
          f"toplam epoch={len(log)}; durma nedeni={stop_reason}", flush=True)
    minutes = (time.time() - t0) / 60

    if best_state is None:
        raise RuntimeError("Geçerli best checkpoint oluşmadı.")
    selected = next(r for r in log if r["epoch"] == best_epoch)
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
                "egitim_suresi_dk": round(minutes, 2), "validation_best": selected,
                "selection_metric": "val_loss", "completed_epochs": len(log),
                "best_val_loss": stopper.best_loss, "stop_reason": stop_reason,
                "early_stopping": {"patience": args.patience, "min_delta": args.min_delta,
                                   "max_epochs": args.max_epochs},
                "manifest_sha256": audit["manifest_sha256"]})
    if device.type == "cuda":
        rep["tepe_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    name = ARCH_NAMES[args.arch]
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
        "version": ("earlystop-diverse-" if args.preprocess == "canonical_v1" else "earlystop-pilot-") + datetime.now().strftime("%Y%m%d-%H%M"),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "hyperparams": to_python({k: v for k, v in vars(args).items() if k not in ("data", "out")}),
        "metrics": to_python({k: rep[k] for k in ("n", "accuracy", "macro_f1", "macro_precision", "macro_recall", "ece", "yanlis_alarm")}),
        "data_summary": to_python(json.loads(summary_path.read_text(encoding="utf-8")).get("kume_etiket")) if summary_path.exists() else None,
    }
    torch.save(ckpt, out / "model.pt")
    save_json(to_python(rep), out / "metrics.json")
    atomic_json(log, out / "egitim_gunlugu.json")
    save_confusion_png(rep, out / "confusion_matrix.png", f"{name} (test)")
    try:
        draw_curves(log, out)
    except Exception as exc:
        print(f"Grafik uyarısı: {exc}")
    if args.arch == "densenet121":
        print("DenseNet-121 deneysel: backend/Grad-CAM entegrasyonu ayrı doğrulanmadan dağıtmayın.")
    print(f"Kaydedildi: {out.resolve()}")


if __name__ == "__main__":  # Windows'ta DataLoader çoklu işlem için zorunlu
    main()
