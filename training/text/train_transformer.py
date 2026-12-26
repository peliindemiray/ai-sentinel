"""
BERTurk (veya XLM-R / DistilBERTurk) ince ayarı — 3 sınıf: Human / AI-Generated / Hybrid
(SRS 2.2.1, EK B.1). RTX 4070 üzerinde birkaç bin örnekle birkaç dakika/epoch sürer.

Kullanım (proje kökünde, sanal ortam etkin):
    python training/text/train_transformer.py
    # karşılaştırma modelleri (model_karsilastirma.bat; üründeki BERTurk modeline dokunmaz):
    python training/text/train_transformer.py --model xlm-roberta-base --freeze-embeddings --out training/data/karsilastirma/xlmr
    python training/text/train_transformer.py --model dbmdz/distilbert-base-turkish-cased --out training/data/karsilastirma/distilberturk

Bellek yetmezse (CUDA out of memory):  --batch-size 4 --grad-accum 4   veya   --max-len 256

Çıktı (backend bu klasörü otomatik yükler):
    backend/models/text/berturk/  config.json, model.safetensors, tokenizer, sentinel_meta.json,
                                  metrics.json, confusion_matrix.png, egitim_egrisi.png
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

import os  # noqa: E402
os.environ.setdefault("USE_HUB_KERNELS", "NO")  # transformers 5: Hub'dan "kernel" kodu indirip çalıştırmayı kapat
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

from app.ml.labels import TEXT_CLASSES  # noqa: E402
from common.calibration import fit_temperature, softmax  # noqa: E402
from common.metrics import classification_report, print_report, save_confusion_png, save_json  # noqa: E402

# "distilbert" önce kontrol edilmeli: "bert-base-turkish" onun da içinde geçiyor
DISPLAY = {"distilbert-base-turkish": "DistilBERTurk", "bert-base-turkish": "BERTurk", "xlm-roberta": "XLM-RoBERTa"}


def display_name(model_name: str) -> str:
    for k, v in DISPLAY.items():
        if k in model_name:
            return v
    return model_name.split("/")[-1]


def load_split(data: Path, name: str) -> pd.DataFrame | None:
    p = data / f"{name}.csv"
    return pd.read_csv(p, encoding="utf-8") if p.exists() else None


@torch.no_grad()
def predict_logits(model, tok, texts, device, max_len, batch_size, amp_dtype) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
        out.append(logits.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(TEXT_CLASSES)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(common.DATA_DIR / "text"))
    ap.add_argument("--model", default="dbmdz/bert-base-turkish-cased")
    ap.add_argument("--out", default=str(common.MODELS_DIR / "text" / "berturk"))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=None, help="Varsayılan: GPU belleğine göre otomatik")
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--patience", type=int, default=2, help="Val macro-F1 bu kadar epoch iyileşmezse dur")
    ap.add_argument("--no-class-weights", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--freeze-embeddings", action="store_true",
                    help="Sözcük gömme matrisini dondur (XLM-R'nin 250 bin sözcüklük matrisi 4 GB kartta bellek yetmezliği yapar)")
    args = ap.parse_args()

    common.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = None
    if device.type == "cuda":
        # bf16 yalnız Ampere (RTX 30xx) ve üstünde donanımsal; GTX 16xx / RTX 20xx'te fp16 kullanılır
        amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        if vram < 6:
            print(f"UYARI: GPU belleği {vram:.1f} GB. Bellek hatası alırsanız: --batch-size 2 --grad-accum 8 --max-len 256  "
                  "(mümkünse eğitimi RTX 4070'li bilgisayarda yapın; model klasörü diğer bilgisayara kopyalanabilir)")
        print(f"GPU: {torch.cuda.get_device_name(0)}  karışık hassasiyet: {amp_dtype}")
    else:
        print("UYARI: CUDA bulunamadı, CPU'da eğitim çok yavaş olur. torch'u CUDA sürümüyle kurduğunuzdan emin olun.")

    # Belleğe göre otomatik ayar (4 GB'lık kartlarda ör. GTX 1650 Ti daha küçük adım ve 256 token)
    low_mem = device.type == "cuda" and torch.cuda.get_device_properties(0).total_memory < 6e9
    if args.batch_size is None:
        args.batch_size = 4 if low_mem else 8
    if args.grad_accum is None:
        args.grad_accum = max(1, 16 // args.batch_size)
    if args.max_len is None:
        args.max_len = 256 if low_mem else 512
    print(f"Ayarlar: batch={args.batch_size}  grad-accum={args.grad_accum}  max-len={args.max_len}  epoch={args.epochs}")

    data = Path(args.data)
    train_df, val_df, test_df = (load_split(data, s) for s in ("train", "val", "test"))
    unseen_df = load_split(data, "test_unseen")
    print(f"Örnek sayısı  train={len(train_df)}  val={len(val_df)}  test={len(test_df)}")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(TEXT_CLASSES),
        id2label=dict(enumerate(TEXT_CLASSES)),
        label2id={c: i for i, c in enumerate(TEXT_CLASSES)},
    ).to(device)
    if args.freeze_embeddings:
        for p in model.get_input_embeddings().parameters():
            p.requires_grad = False
    n_total = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parametre: toplam {n_total / 1e6:.1f} M, eğitilen {n_trainable / 1e6:.1f} M")

    y_train = train_df["label_id"].astype(int).to_numpy()
    counts = np.bincount(y_train, minlength=len(TEXT_CLASSES))
    if args.no_class_weights:
        weights = None
    else:  # dengesiz sınıflar için ters frekans ağırlığı
        w = counts.sum() / (len(counts) * np.maximum(counts, 1))
        weights = torch.tensor(w, dtype=torch.float32, device=device)
        print("Sınıf ağırlıkları:", dict(zip(TEXT_CLASSES, np.round(w, 3))))
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    train_items = list(zip(train_df["text"].astype(str), y_train))

    def collate(batch):
        texts, labels = zip(*batch)
        enc = tok(list(texts), truncation=True, max_length=args.max_len, padding=True, return_tensors="pt")
        return enc, torch.tensor(labels)

    loader = DataLoader(train_items, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(args.seed))
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optim = torch.optim.AdamW(params, lr=args.lr)
    total_steps = math.ceil(len(loader) / args.grad_accum) * args.epochs
    warm = max(1, int(args.warmup * total_steps))
    # Doğrusal ısınma + doğrusal azalma öğrenme oranı planı
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: (s + 1) / warm if s < warm else max(0.0, (total_steps - s) / max(1, total_steps - warm)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best_f1, best_epoch, bad, log = -1.0, 0, 0, []
    val_texts = val_df["text"].astype(str).tolist()
    y_val = val_df["label_id"].astype(int).to_numpy()
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running, n_batches = 0.0, 0
        optim.zero_grad(set_to_none=True)
        for step, (enc, labels) in enumerate(loader, 1):
            enc, labels = enc.to(device), labels.to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
            loss = loss_fn(logits.float(), labels) / args.grad_accum
            scaler.scale(loss).backward()
            if step % args.grad_accum == 0 or step == len(loader):
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optim)
                scaler.update()
                optim.zero_grad(set_to_none=True)
                sched.step()
            running += loss.item() * args.grad_accum
            n_batches += 1
            if step % 50 == 0:
                print(f"  epoch {epoch} adım {step}/{len(loader)}  kayıp={running / n_batches:.4f}")

        val_logits = predict_logits(model, tok, val_texts, device, args.max_len, args.batch_size * 2, amp_dtype)
        rep = classification_report(y_val, softmax(val_logits), TEXT_CLASSES)
        log.append({"epoch": epoch, "egitim_kaybi": running / max(n_batches, 1), "val_macro_f1": rep["macro_f1"], "val_accuracy": rep["accuracy"]})
        print(f"Epoch {epoch}: eğitim kaybı={log[-1]['egitim_kaybi']:.4f}  val macro-F1={rep['macro_f1']:.4f}  val acc={rep['accuracy']:.4f}")
        if rep["macro_f1"] > best_f1:
            best_f1, best_epoch, bad = rep["macro_f1"], epoch, 0
            model.save_pretrained(out)  # en iyi model (validation'a göre)
            tok.save_pretrained(out)
            print(f"  -> en iyi model kaydedildi (epoch {epoch})")
        else:
            bad += 1
            if bad >= args.patience:
                print("Erken durdurma: validation başarımı iyileşmiyor.")
                break

    train_minutes = (time.time() - t_start) / 60
    # En iyi modeli yeniden yükle, validation ile kalibre et, test et
    model = AutoModelForSequenceClassification.from_pretrained(out).to(device)
    val_logits = predict_logits(model, tok, val_texts, device, args.max_len, args.batch_size * 2, amp_dtype)
    temperature = fit_temperature(val_logits, y_val)
    test_logits = predict_logits(model, tok, test_df["text"].astype(str).tolist(), device, args.max_len, args.batch_size * 2, amp_dtype)
    y_test = test_df["label_id"].astype(int).to_numpy()
    rep_raw = classification_report(y_test, softmax(test_logits, 1.0), TEXT_CLASSES)
    rep = classification_report(y_test, softmax(test_logits, temperature), TEXT_CLASSES)
    rep["ece_kalibrasyon_oncesi"] = rep_raw["ece"]
    rep["sicaklik"] = temperature
    rep["en_iyi_epoch"] = best_epoch
    rep["egitim_suresi_dk"] = round(train_minutes, 2)
    rep["parametre_milyon"] = round(n_total / 1e6, 1)
    rep["egitilen_parametre_milyon"] = round(n_trainable / 1e6, 1)
    if torch.cuda.is_available():
        rep["tepe_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    name = display_name(args.model)
    print_report(rep, "metin", f"{name} — TEST kümesi (T={temperature:.3f}, kalibrasyon öncesi ECE={rep_raw['ece']:.4f})")

    if unseen_df is not None and len(unseen_df):
        ul = predict_logits(model, tok, unseen_df["text"].astype(str).tolist(), device, args.max_len, args.batch_size * 2, amp_dtype)
        rep["gorulmemis_uretici"] = classification_report(unseen_df["label_id"].astype(int).to_numpy(), softmax(ul, temperature), TEXT_CLASSES)
        print_report(rep["gorulmemis_uretici"], "metin", f"{name} — GÖRÜLMEMİŞ ÜRETİCİ testi")

    summary_path = data / "summary.json"
    meta = {
        "classes": TEXT_CLASSES,
        "display_name": name,
        "base_model": args.model,
        "version": "pilot-" + datetime.now().strftime("%Y%m%d-%H%M"),
        "max_len": args.max_len,
        "temperature": temperature,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "hyperparams": {k: v for k, v in vars(args).items() if k not in ("data", "out")},
        "metrics": {k: rep[k] for k in ("n", "accuracy", "macro_f1", "macro_precision", "macro_recall", "ece", "yanlis_alarm")},
        "data_summary": json.loads(summary_path.read_text(encoding="utf-8")).get("sinif_dagilimi") if summary_path.exists() else None,
    }
    save_json(meta, out / "sentinel_meta.json")
    save_json(rep, out / "metrics.json")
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
    print(f"Model ve sonuçlar kaydedildi: {out.resolve()}")


if __name__ == "__main__":
    main()
