"""
Görsel modelin bozulmalara dayanıklılığı (NFR-17, EK A.6.2).

Test kümesi her bozulma ayrı ayrı uygulanarak yeniden değerlendirilir:
  JPEG kalite 50 · %50 yeniden boyutlandırma · Gaussian Blur 5×5 (σ=1)
ΔMacro-F1 = bozulmamış F1 − bozulmuş F1 ; hedef ≤ 0,10

Kullanım:
    python training/image/evaluate_robustness.py --model backend/models/image/convnext_tiny/model.pt
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from app.ml.image_arch import build_model, eval_transform  # noqa: E402
from app.ml.labels import IMAGE_CLASSES  # noqa: E402
from common.calibration import softmax  # noqa: E402
from common.metrics import classification_report, save_json  # noqa: E402


def jpeg50(img):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=50)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def resize50(img):
    return img.resize((max(1, img.width // 2), max(1, img.height // 2)), Image.BICUBIC)


def blur5(img):
    return Image.fromarray(cv2.GaussianBlur(np.asarray(img), (5, 5), 1.0))


CONDITIONS = {"bozulmamis": lambda im: im, "jpeg_q50": jpeg50, "yeniden_boyut_50": resize50, "gauss_5x5_s1": blur5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(common.MODELS_DIR / "image" / "convnext_tiny" / "model.pt"))
    ap.add_argument("--data", default=str(common.DATA_DIR / "images"))
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.model, map_location="cpu", weights_only=True)
    model = build_model(ckpt["arch"], len(IMAGE_CLASSES), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    tf = eval_transform(ckpt.get("img_size", 224), ckpt.get("preprocess", "legacy_v1"))
    temp = float(ckpt.get("temperature", 1.0))

    root = Path(args.data)
    with open(root / "manifest.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == args.split]
    y = np.array([int(r["label_id"]) for r in rows])
    results = {}
    for name, fn in CONDITIONS.items():
        logits = []
        with torch.no_grad():
            for i in range(0, len(rows), 32):
                batch = torch.stack([tf(fn(Image.open(root / r["path"]).convert("RGB"))) for r in rows[i : i + 32]])
                logits.append(model(batch.to(device)).float().cpu().numpy())
        rep = classification_report(y, softmax(np.concatenate(logits), temp), IMAGE_CLASSES)
        results[name] = {"macro_f1": rep["macro_f1"], "accuracy": rep["accuracy"], "ai_recall": rep["sinif_bazli"]["AI-Generated"]["recall"]}
        print(f"{name:<18} macro-F1={rep['macro_f1']:.4f}  acc={rep['accuracy']:.4f}")
    base = results["bozulmamis"]["macro_f1"]
    print(f"\n{'Bozulma':<18}{'Macro-F1':>10}{'ΔMacro-F1':>12}  Hedef    Durum (NFR-17)")
    for name, r in results.items():
        if name == "bozulmamis":
            continue
        d = base - r["macro_f1"]
        r["delta_macro_f1"] = d
        r["durum"] = "Sağlandı" if d <= 0.10 else "Sağlanmadı"
        print(f"{name:<18}{r['macro_f1']:>10.4f}{d:>12.4f}  <= 0.10   {r['durum']}")
    out = Path(args.model).parent / "robustness.json"
    save_json(results, out)
    print(f"\nKaydedildi: {out}")


if __name__ == "__main__":
    main()
