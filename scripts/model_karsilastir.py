"""
Metin modellerinin karşılaştırması (midterm iş-zaman planı 2.3: BERTurk – XLM-RoBERTa – DistilBERTurk).

Tüm modeller AYNI test kümesinde (training/data/text/test.csv; eğitimde hiç kullanılmayan 15 makale) ölçülür.
Her model kendi doğrulama kümesinde öğrenilen sıcaklık (T) ile kalibre edilir. TF-IDF taban modeli de eklenir.

Ölçülenler:
  - 3 sınıf: doğruluk, makro-F1, yanlış alarm, AUROC, ECE
  - Arayüzdeki ikili gösterim (P_YZ = P_yapay zekâ + P_hibrit): doğruluk, makro-F1, yanlış alarm, yakalama, AUROC
  - Üreticiye ve veri kaynağına göre kırılım
  - Model boyutu, eğitim süresi, tepe bellek, paragraf başına çıkarım süresi
  - BERTurk'e göre fark: McNemar kesin testi ve makaleye göre bootstrap %95 güven aralığı

Kullanım (proje kök klasöründe):  python scripts/model_karsilastir.py
Çıktılar: reports/model_karsilastirma/sonuc.md, sonuc.json, tahminler.csv
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
import common  # noqa: E402,F401  (backend yolunu ekler)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app.ml.labels import TEXT_CLASSES  # noqa: E402
from common.calibration import softmax  # noqa: E402
from common.metrics import classification_report  # noqa: E402

MODELS = [
    ("BERTurk", ROOT / "backend" / "models" / "text" / "berturk"),
    ("XLM-RoBERTa", ROOT / "training" / "data" / "karsilastirma" / "xlmr"),
    ("DistilBERTurk", ROOT / "training" / "data" / "karsilastirma" / "distilberturk"),
]
TFIDF_PATH = ROOT / "backend" / "models" / "text" / "tfidf" / "model.joblib"
BINARY = ["İnsan", "Yapay zekâ"]


def generator_family(g: str) -> str:
    g = str(g or "")
    if not g or g == "human":
        return "(insan)"
    if g.startswith("ollama:"):
        name = g.split(":")[1]
        return {"gemma3": "Gemma 3 4B", "qwen3": "Qwen 3 4B", "llama3.1": "Llama 3.1 8B"}.get(name, name)
    if g.startswith("gemini"):
        return "Gemini Flash"
    return g


def data_group(source_id: str) -> str:
    f = str(source_id).split("::")[0].lower()
    if f == "all_articles.csv":
        return "İlk derlem"
    if "oyku" in f:
        return "Dış veri (Öykü)"
    if "cumle" in f:
        return "Cümle bazlı ek"
    return "Yeni dergiler"


def folder_mb(d: Path) -> float:
    return sum(p.stat().st_size for p in d.glob("*") if p.suffix in (".safetensors", ".bin")) / 1e6


def transformer_probs(texts: list[str], model_dir: Path, batch_size: int, speed_n: int) -> tuple[np.ndarray, dict]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    meta = json.loads((model_dir / "sentinel_meta.json").read_text(encoding="utf-8"))
    if meta.get("classes", TEXT_CLASSES) != TEXT_CLASSES:
        sys.exit(f"HATA: sınıf sırası uyumsuz ({model_dir}): {meta.get('classes')}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    max_len = int(meta.get("max_len", 256))
    logits = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i : i + batch_size], truncation=True, max_length=max_len, padding=True,
                      return_tensors="pt").to(device)
            logits.append(model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits.float().cpu().numpy())
            print(f"\r  {model_dir.name}: {min(i + batch_size, len(texts))}/{len(texts)}", end="", flush=True)
        print()
        # Çıkarım süresi: tek paragraf (sunucudaki gibi), ısınmadan sonra
        times = []
        for j, t in enumerate(texts[: speed_n + 5]):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            enc = tok([t], truncation=True, max_length=max_len, return_tensors="pt").to(device)
            model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            if device.type == "cuda":
                torch.cuda.synchronize()
            if j >= 5:
                times.append((time.perf_counter() - t0) * 1000)
    metrics_path = model_dir / "metrics.json"
    trained = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    info = {
        "surum": meta.get("version"),
        "temel_model": meta.get("base_model"),
        "sicaklik": float(meta.get("temperature", 1.0)),
        "max_len": max_len,
        "parametre_milyon": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "egitilen_parametre_milyon": trained.get("egitilen_parametre_milyon"),
        "boyut_mb": round(folder_mb(model_dir), 0),
        "egitim_suresi_dk": trained.get("egitim_suresi_dk"),
        "en_iyi_epoch": trained.get("en_iyi_epoch"),
        "tepe_vram_gb": trained.get("tepe_vram_gb"),
        "hiperparametreler": meta.get("hyperparams"),
        "cikarim_ms_ortalama": round(float(np.mean(times)), 1) if times else None,
        "cikarim_ms_medyan": round(float(np.median(times)), 1) if times else None,
        "cihaz": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
    }
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return softmax(np.concatenate(logits), info["sicaklik"]), info


def tfidf_probs(texts: list[str], speed_n: int) -> tuple[np.ndarray, dict] | None:
    if not TFIDF_PATH.exists():
        return None
    from app.ml.text_tfidf import TfidfTextModel

    m = TfidfTextModel(TFIDF_PATH)
    probs = np.stack([m.predict(t)[0] for t in texts])
    times = []
    for t in texts[:speed_n]:
        t0 = time.perf_counter()
        m.predict(t)
        times.append((time.perf_counter() - t0) * 1000)
    info = {"boyut_mb": round(TFIDF_PATH.stat().st_size / 1e6, 1), "cikarim_ms_ortalama": round(float(np.mean(times)), 1),
            "cikarim_ms_medyan": round(float(np.median(times)), 1), "cihaz": "CPU"}
    return probs, info


# ----------------------------------------------------------------------------- ölçütler
def summarize(y: np.ndarray, p: np.ndarray) -> dict:
    r3 = classification_report(y, p, TEXT_CLASSES)
    pyz = p[:, 1] + p[:, 2]
    yb = (y != 0).astype(int)
    r2 = classification_report(yb, np.stack([1 - pyz, pyz], 1), BINARY)
    return {
        "uc_sinif": {k: r3[k] for k in ("accuracy", "macro_f1", "macro_precision", "macro_recall", "ece", "yanlis_alarm",
                                        "auroc_ovr_macro", "karisiklik_matrisi") if k in r3}
        | {"sinif_bazli": r3["sinif_bazli"]},
        "ikili": {"accuracy": r2["accuracy"], "macro_f1": r2["macro_f1"], "yanlis_alarm": r2["yanlis_alarm"],
                  "yz_kesinlik": r2["sinif_bazli"]["Yapay zekâ"]["precision"],
                  "yz_yakalama": r2["sinif_bazli"]["Yapay zekâ"]["recall"], "auroc": r2.get("auroc"),
                  "karisiklik_matrisi": r2["karisiklik_matrisi"]},
    }


def macro_f1_fast(y: np.ndarray, pred: np.ndarray, k: int) -> float:
    f = []
    for c in range(k):
        tp = np.sum((pred == c) & (y == c))
        fp = np.sum((pred == c) & (y != c))
        fn = np.sum((pred != c) & (y == c))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(f))


def mcnemar_exact(ok_a: np.ndarray, ok_b: np.ndarray) -> dict:
    """Kesin (binom) McNemar testi: yalnız birinin doğru bildiği örnekler sayılır."""
    b = int(np.sum(ok_a & ~ok_b))
    c = int(np.sum(~ok_a & ok_b))
    n = b + c
    if n == 0:
        return {"yalniz_A_dogru": b, "yalniz_B_dogru": c, "p": 1.0}
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return {"yalniz_A_dogru": b, "yalniz_B_dogru": c, "p": min(1.0, 2 * tail)}


def bootstrap_diff(df: pd.DataFrame, preds: dict, ref: str, n_boot: int, seed: int = 2026) -> dict:
    """Makaleleri (belge) yeniden örnekleyerek makro-F1 farkı için %95 güven aralığı."""
    rng = np.random.default_rng(seed)
    docs = df["source_id"].unique()
    idx_by_doc = {d: np.where(df["source_id"].to_numpy() == d)[0] for d in docs}
    y = df["label_id"].to_numpy()
    out = {m: [] for m in preds if m != ref}
    for _ in range(n_boot):
        idx = np.concatenate([idx_by_doc[d] for d in rng.choice(docs, size=len(docs), replace=True)])
        f_ref = macro_f1_fast(y[idx], preds[ref][idx], 3)
        for m in out:
            out[m].append(macro_f1_fast(y[idx], preds[m][idx], 3) - f_ref)
    return {m: {"ortalama_fark": float(np.mean(v)), "alt": float(np.percentile(v, 2.5)), "ust": float(np.percentile(v, 97.5))}
            for m, v in out.items()}


def compare(df: pd.DataFrame, probs: dict, infos: dict, n_boot: int = 1000) -> dict:
    y = df["label_id"].to_numpy().astype(int)
    res = {"n": int(len(df)), "makale": int(df["source_id"].nunique()), "modeller": {}}
    for m, p in probs.items():
        res["modeller"][m] = {"bilgi": infos.get(m, {}), **summarize(y, p)}
        pyz = p[:, 1] + p[:, 2]
        ai = df["label_id"].to_numpy() != 0
        res["modeller"][m]["ureticiye_gore_yakalama"] = {
            g: float((pyz[ai & (df["ureten_model"].to_numpy() == g)] > 0.5).mean())
            for g in sorted(df.loc[ai, "ureten_model"].unique())}
        res["modeller"][m]["veriye_gore"] = {
            g: {"n": int((df["veri"] == g).sum()),
                "uc_sinif_dogruluk": float((p.argmax(1)[df["veri"].to_numpy() == g] == y[df["veri"].to_numpy() == g]).mean()),
                "ikili_dogruluk": float(((pyz > 0.5).astype(int)[df["veri"].to_numpy() == g]
                                         == (y[df["veri"].to_numpy() == g] != 0)).mean())}
            for g in df["veri"].unique()}
    ref = "BERTurk" if "BERTurk" in probs else next(iter(probs))
    preds = {m: p.argmax(1) for m, p in probs.items()}
    res["referans"] = ref
    res["mcnemar_uc_sinif"] = {m: mcnemar_exact(preds[ref] == y, preds[m] == y) for m in probs if m != ref}
    bin_ok = {m: ((p[:, 1] + p[:, 2] > 0.5).astype(int) == (y != 0)) for m, p in probs.items()}
    res["mcnemar_ikili"] = {m: mcnemar_exact(bin_ok[ref], bin_ok[m]) for m in probs if m != ref}
    res["bootstrap_makro_f1_farki"] = bootstrap_diff(df, preds, ref, n_boot)
    return res


# ----------------------------------------------------------------------------- rapor
def pct(x) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"%{100 * x:.1f}".replace(".", ",")


def num(x, d=3) -> str:
    return "—" if x is None else f"{x:.{d}f}".replace(".", ",")


def to_markdown(res: dict) -> str:
    M = res["modeller"]
    md = ["# Metin modellerinin karşılaştırması (test kümesi)", "",
          f"- Test kümesi: {res['n']} paragraf, {res['makale']} makale (eğitimde hiç kullanılmadı)",
          "- Her model kendi doğrulama kümesinde öğrenilen sıcaklıkla kalibre edildi; aynı veri bölmeleri ve aynı ayarlar.", "",
          "## Genel", "",
          "| Model | Parametre (M) | Eğitim (dk) | En iyi tur | Tepe bellek (GB) | 3 sınıf doğruluk | Makro-F1 | İkili doğruluk | "
          "İkili makro-F1 | Yanlış alarm (ikili) | YZ yakalama | AUROC (ikili) | ECE | Çıkarım (ms/paragraf) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, r in M.items():
        b, u, i = r["bilgi"], r["uc_sinif"], r["ikili"]
        md.append(f"| {m} | {b.get('parametre_milyon', '—')} | {b.get('egitim_suresi_dk', '—')} | {b.get('en_iyi_epoch', '—')} | "
                  f"{b.get('tepe_vram_gb', '—')} | {pct(u['accuracy'])} | {num(u['macro_f1'])} | {pct(i['accuracy'])} | "
                  f"{num(i['macro_f1'])} | {pct(i['yanlis_alarm'])} | {pct(i['yz_yakalama'])} | {num(i['auroc'])} | "
                  f"{num(u['ece'])} | {b.get('cikarim_ms_ortalama', '—')} |")
    gens = sorted({g for r in M.values() for g in r["ureticiye_gore_yakalama"]})
    md += ["", "## Üreticiye göre yakalama (yapay zekâ + hibrit örnekler, ikili karar)", "",
           "| Model | " + " | ".join(gens) + " |", "|---|" + "---|" * len(gens)]
    for m, r in M.items():
        md.append(f"| {m} | " + " | ".join(pct(r["ureticiye_gore_yakalama"].get(g)) for g in gens) + " |")
    groups = list(next(iter(M.values()))["veriye_gore"])
    md += ["", "## Veri kaynağına göre (3 sınıf doğruluk / ikili doğruluk)", "",
           "| Model | " + " | ".join(f"{g} (n={next(iter(M.values()))['veriye_gore'][g]['n']})" for g in groups) + " |",
           "|---|" + "---|" * len(groups)]
    for m, r in M.items():
        md.append(f"| {m} | " + " | ".join(f"{pct(r['veriye_gore'][g]['uc_sinif_dogruluk'])} / {pct(r['veriye_gore'][g]['ikili_dogruluk'])}"
                                           for g in groups) + " |")
    ref = res["referans"]
    md += ["", f"## {ref} ile fark", "",
           "| Model | Makro-F1 farkı (bootstrap ort.) | %95 GA (makaleye göre) | McNemar p (3 sınıf) | McNemar p (ikili) |",
           "|---|---|---|---|---|"]
    for m, d in res["bootstrap_makro_f1_farki"].items():
        md.append(f"| {m} | {num(d['ortalama_fark'])} | [{num(d['alt'])}; {num(d['ust'])}] | "
                  f"{num(res['mcnemar_uc_sinif'][m]['p'])} | {num(res['mcnemar_ikili'][m]['p'])} |")
    md += ["", "Not: Güven aralığı sıfırı içeriyorsa veya p ≥ 0,05 ise fark bu test kümesiyle istatistiksel olarak gösterilemez.", ""]
    return "\n".join(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--hiz-ornek", type=int, default=100, help="Çıkarım süresi için kaç paragraf")
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()

    path = ROOT / "training" / "data" / "text" / "test.csv"
    if not path.exists():
        sys.exit(f"HATA: {path} yok.")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df["label_id"] = df["label_id"].astype(int)
    df["veri"] = df["source_id"].map(data_group)
    df["ureten_model"] = df["generator"].map(generator_family)
    texts = df["text"].astype(str).tolist()
    print(f"Test kümesi: {len(df)} paragraf, {df['source_id'].nunique()} makale")

    probs, infos = {}, {}
    for name, d in MODELS:
        if (d / "config.json").exists() and (d / "sentinel_meta.json").exists():
            print(f"{name} ölçülüyor...")
            probs[name], infos[name] = transformer_probs(texts, d, args.batch_size, args.hiz_ornek)
        else:
            print(f"{name}: model yok ({d}), atlandı.")
    tf = tfidf_probs(texts, args.hiz_ornek)
    if tf is not None:
        probs["TF-IDF + LR"], infos["TF-IDF + LR"] = tf
    if len(probs) < 2:
        sys.exit("HATA: karşılaştırma için en az iki model gerekli.")

    res = compare(df, probs, infos, args.bootstrap)
    out = ROOT / "reports" / "model_karsilastirma"
    out.mkdir(parents=True, exist_ok=True)
    (out / "sonuc.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "sonuc.md").write_text(to_markdown(res), encoding="utf-8")
    pred = df[["sample_id", "label_id", "veri", "ureten_model", "source_id"]].copy()
    for m, p in probs.items():
        for k in range(3):
            pred[f"{m}_p{k}"] = np.round(p[:, k], 6)
    pred.to_csv(out / "tahminler.csv", index=False, encoding="utf-8-sig")
    print(to_markdown(res))
    print(f"Sonuçlar: {out / 'sonuc.md'}")


if __name__ == "__main__":
    main()
