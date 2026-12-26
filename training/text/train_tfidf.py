"""
Klasik baseline: TF-IDF + Logistic Regression (SRS 2.2, EK B.1 pilot planı).

Neden? Transformer modelinin (BERTurk) getirdiği kazancı göstermek için aynı
veri bölmeleri üzerinde basit bir referans gerekir. Ayrıca CPU'da saniyeler
içinde eğitildiği için, BERTurk eğitilmeden önce uygulamanın uçtan uca
çalıştırılmasını sağlar.

Kullanım:
    python training/text/train_tfidf.py
Çıktı:
    backend/models/text/tfidf/model.joblib, metrics.json, confusion_matrix.png
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from app.ml.labels import TEXT_CLASSES  # noqa: E402
from app.ml.text_preprocess import turkish_lower  # noqa: E402
from common.calibration import fit_temperature, softmax  # noqa: E402
from common.metrics import classification_report, print_report, save_confusion_png, save_json  # noqa: E402


def load(split_dir: Path, name: str):
    df = pd.read_csv(split_dir / f"{name}.csv", encoding="utf-8")
    return [turkish_lower(t) for t in df["text"].astype(str)], df["label_id"].astype(int).to_numpy()


def build(c: float) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=False, ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True)),
        ("clf", LogisticRegression(C=c, max_iter=3000, class_weight="balanced")),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(common.DATA_DIR / "text"))
    ap.add_argument("--out", default=str(common.MODELS_DIR / "text" / "tfidf"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    common.set_seed(args.seed)
    data = Path(args.data)

    Xtr, ytr = load(data, "train")
    Xva, yva = load(data, "val")
    Xte, yte = load(data, "test")
    print(f"Örnek sayısı  train={len(ytr)}  val={len(yva)}  test={len(yte)}")

    # Düzenlileştirme katsayısı C yalnız validation kümesine göre seçilir (test'e bakılmaz)
    best = None
    for c in (0.25, 0.5, 1, 2, 4, 8, 16):
        pipe = build(c).fit(Xtr, ytr)
        rep = classification_report(yva, pipe.predict_proba(Xva), TEXT_CLASSES)
        print(f"C={c:<5} val macro-F1={rep['macro_f1']:.4f}")
        if best is None or rep["macro_f1"] > best[0]:
            best = (rep["macro_f1"], c, pipe)
    _, c, pipe = best
    print(f"Seçilen C = {c}")

    # Sıcaklık kalibrasyonu (validation)
    log_val = np.log(np.clip(pipe.predict_proba(Xva), 1e-12, 1))
    temperature = fit_temperature(log_val, yva)
    log_test = np.log(np.clip(pipe.predict_proba(Xte), 1e-12, 1))
    rep_raw = classification_report(yte, softmax(log_test, 1.0), TEXT_CLASSES)
    rep = classification_report(yte, softmax(log_test, temperature), TEXT_CLASSES)
    rep["ece_kalibrasyon_oncesi"] = rep_raw["ece"]
    rep["sicaklik"] = temperature
    print_report(rep, "metin", f"TF-IDF + LR — TEST kümesi (T={temperature:.3f}, kalibrasyon öncesi ECE={rep_raw['ece']:.4f})")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = data / "summary.json"
    bundle = {
        "pipeline": pipe,
        "classes": TEXT_CLASSES,
        "display_name": "TF-IDF + Logistic Regression",
        "version": "baseline-" + datetime.now().strftime("%Y%m%d-%H%M"),
        "temperature": temperature,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "hyperparams": {"C": c, "ngram_range": [1, 2], "min_df": 2, "class_weight": "balanced", "seed": args.seed},
        "metrics": {k: rep[k] for k in ("n", "accuracy", "macro_f1", "macro_precision", "macro_recall", "ece", "yanlis_alarm")},
        "data_summary": json.loads(summary_path.read_text(encoding="utf-8")).get("sinif_dagilimi") if summary_path.exists() else None,
    }
    joblib.dump(bundle, out / "model.joblib")
    save_json(rep, out / "metrics.json")
    save_confusion_png(rep, out / "confusion_matrix.png", "TF-IDF + LR (test)")
    print(f"Model kaydedildi: {out.resolve()}")


if __name__ == "__main__":
    main()
