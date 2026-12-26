"""
Değerlendirme metrikleri — SRS EK A.6.2'deki tanımlarla birebir.

Accuracy = doğru / toplam
Precision_c = TP_c / (TP_c + FP_c);  Recall_c = TP_c / (TP_c + FN_c)
F1_c = 2·P·R / (P + R);  Macro = sınıf ortalaması; sıfır paydalı metrik 0 kabul edilir.
ECE: maksimum sınıf skoru üzerinden 10 eşit genişlikli güven aralığında
     |doğruluk − ortalama güven| farklarının örnek ağırlıklı ortalaması.
Yanlış alarm (NFR-18): Human → AI/Hybrid oranı; Real → AI oranı.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def confusion_matrix(y_true, y_pred, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def _safe_div(a, b):
    return float(a) / float(b) if b else 0.0


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += mask.sum() / n * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def classification_report(y_true, probs: np.ndarray, classes: list[str]) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    y_pred = probs.argmax(axis=1)
    k = len(classes)
    cm = confusion_matrix(y_true, y_pred, k)
    per_class = {}
    for c in range(k):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        p, r = _safe_div(tp, tp + fp), _safe_div(tp, tp + fn)
        per_class[classes[c]] = {
            "precision": p,
            "recall": r,
            "f1": _safe_div(2 * p * r, p + r),
            "destek": int(cm[c, :].sum()),
        }
    rep = {
        "n": int(len(y_true)),
        "accuracy": _safe_div(np.trace(cm), cm.sum()),
        "macro_precision": float(np.mean([v["precision"] for v in per_class.values()])),
        "macro_recall": float(np.mean([v["recall"] for v in per_class.values()])),
        "macro_f1": float(np.mean([v["f1"] for v in per_class.values()])),
        "ece": expected_calibration_error(probs, y_true),
        "sinif_bazli": per_class,
        "karisiklik_matrisi": cm.tolist(),
        "siniflar": classes,
    }
    neg = 0  # Human veya Real her zaman 0. sınıf
    rep["yanlis_alarm"] = _safe_div(cm[neg, 1:].sum(), cm[neg, :].sum())
    try:
        from sklearn.metrics import roc_auc_score

        if k == 2:
            rep["auroc"] = float(roc_auc_score(y_true, probs[:, 1]))
        else:
            rep["auroc_ovr_macro"] = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except Exception:
        pass
    return rep


def srs_check(rep: dict, modality: str) -> list[dict]:
    """Ölçülen değerleri SRS başarı ölçütleriyle (SC-03..07, SC-11) karşılaştırır."""
    pc = rep["sinif_bazli"]
    rows = [
        ("SC-03/05", "Accuracy", rep["accuracy"], ">=", 0.85),
        ("SC-04/06", "Macro-F1", rep["macro_f1"], ">=", 0.80),
        ("SC-04/06", "Macro-Precision", rep["macro_precision"], ">=", 0.80),
        ("SC-04/06", "Macro-Recall", rep["macro_recall"], ">=", 0.80),
    ]
    if modality == "metin":
        rows += [
            ("SC-04", "AI-Generated Recall", pc["AI-Generated"]["recall"], ">=", 0.75),
            ("SC-04", "Hybrid Recall", pc["Hybrid"]["recall"], ">=", 0.75),
            ("SC-07", "Human Recall", pc["Human"]["recall"], ">=", 0.85),
            ("SC-07", "Yanlış alarm (Human→AI/Hybrid)", rep["yanlis_alarm"], "<=", 0.15),
        ]
    else:
        rows += [
            ("SC-06", "AI-Generated Recall", pc["AI-Generated"]["recall"], ">=", 0.75),
            ("SC-07", "Real Recall", pc["Real"]["recall"], ">=", 0.85),
            ("SC-07", "Yanlış alarm (Real→AI)", rep["yanlis_alarm"], "<=", 0.15),
        ]
    rows.append(("SC-11", "ECE", rep["ece"], "<=", 0.10))
    out = []
    for sc, name, val, op, target in rows:
        ok = val >= target if op == ">=" else val <= target
        out.append({"olcut": sc, "metrik": name, "olculen": round(val, 4), "hedef": f"{op} {target}", "durum": "Sağlandı" if ok else "Sağlanmadı"})
    return out


def print_report(rep: dict, modality: str, title: str = "") -> None:
    print("\n" + "=" * 72)
    print(title or "DEĞERLENDİRME")
    print("=" * 72)
    print(f"Örnek sayısı: {rep['n']}")
    print(f"{'Sınıf':<15}{'Precision':>11}{'Recall':>9}{'F1':>8}{'Destek':>9}")
    for c, v in rep["sinif_bazli"].items():
        print(f"{c:<15}{v['precision']:>11.3f}{v['recall']:>9.3f}{v['f1']:>8.3f}{v['destek']:>9}")
    print("Karışıklık matrisi (satır = gerçek, sütun = tahmin):")
    classes = rep["siniflar"]
    print(" " * 15 + "".join(f"{c[:12]:>14}" for c in classes))
    for c, row in zip(classes, rep["karisiklik_matrisi"]):
        print(f"{c[:14]:<15}" + "".join(f"{x:>14}" for x in row))
    print("\nSRS başarı ölçütleriyle karşılaştırma (pilot sonuç):")
    print(f"{'Ölçüt':<10}{'Metrik':<34}{'Ölçülen':>9}  {'Hedef':<8}  Durum")
    for r in srs_check(rep, modality):
        print(f"{r['olcut']:<10}{r['metrik']:<34}{r['olculen']:>9.4f}  {r['hedef']:<8}  {r['durum']}")
    print("=" * 72 + "\n")


def save_confusion_png(rep: dict, path: Path, title: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    cm = np.array(rep["karisiklik_matrisi"])
    classes = rep["siniflar"]
    fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=150)
    ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(classes)), classes, rotation=20)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    ax.set_title(title, fontsize=10)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black" if cm[i, j] < cm.max() * 0.6 else "white")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
