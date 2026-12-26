"""
Metin modellerinin (BERTurk + TF-IDF) test başarısını ayrıntılı ölçer.

Eğitim sonunda yazılan tek sayının ötesine geçer: sonuçları veri kaynağına (bizim üretim /
ekipten gelen ek veri), yapay zekâ modeline (Gemma / Qwen / Gemini ...) ve makaleye göre ayırır.

Kullanım (proje kök klasöründe):
    python scripts/metin_test.py                      # test kümesi
    python scripts/metin_test.py --split val          # doğrulama kümesi (eğitimde erken durdurma için kullanıldı!)
    python scripts/metin_test.py --csv dosya.csv      # dışarıdan gelen ayrı bir test dosyası (all_articles biçimi)
    python scripts/metin_test.py --demo-ornekleri     # ayrıca demo için doğru tahmin edilen örnekleri seçer

Çıktılar: reports/metin_test/<küme>/ altında sonuc.md (rapora konabilir), tahminler.csv, karisiklik.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # transformers 5: Hub'dan "kernel" kodu indirip çalıştırmayı kapat
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
import common  # noqa: E402,F401  (backend yolunu ekler)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app.ml.labels import TEXT_CLASSES  # noqa: E402
from common.calibration import softmax  # noqa: E402
from common.metrics import classification_report, save_confusion_png  # noqa: E402

TR = {"Human": "İnsan", "AI-Generated": "Yapay zekâ", "Hybrid": "Hibrit"}
LABEL_MAP = {"human": 0, "ai": 1, "hybrid": 2, "Human": 0, "AI-Generated": 1, "Hybrid": 2}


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


def load_data(args) -> tuple[pd.DataFrame, str]:
    if args.csv:
        df = pd.read_csv(args.csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        df["label_id"] = df["label"].map(LABEL_MAP)
        df = df[df["label_id"].notna() & (df["text"].str.split().str.len() >= 20)].copy()
        df["label_id"] = df["label_id"].astype(int)
        df["source_id"] = Path(args.csv).name + "::" + df.get("source", df.get("source_id", "")).astype(str)
        return df, Path(args.csv).stem
    path = ROOT / "training" / "data" / "text" / f"{args.split}.csv"
    if not path.exists():
        sys.exit(f"HATA: {path} yok. Önce metin_modeli_egit.bat çalıştırılmalı.")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df["label_id"] = df["label_id"].astype(int)
    return df, args.split


def berturk_probs(texts: list[str], model_dir: Path, batch_size: int) -> tuple[np.ndarray, dict]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    meta = json.loads((model_dir / "sentinel_meta.json").read_text(encoding="utf-8"))
    if meta.get("classes", TEXT_CLASSES) != TEXT_CLASSES:
        sys.exit(f"HATA: sınıf sırası uyumsuz: {meta.get('classes')}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    max_len = int(meta.get("max_len", 256))
    logits = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i : i + batch_size], truncation=True, max_length=max_len, padding=True,
                      return_tensors="pt").to(device)
            logits.append(model(**enc).logits.float().cpu().numpy())
            print(f"\r  BERTurk: {min(i + batch_size, len(texts))}/{len(texts)}", end="", flush=True)
    print()
    return softmax(np.concatenate(logits), float(meta.get("temperature", 1.0))), meta


def tfidf_probs(texts: list[str], path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    from app.ml.text_tfidf import TfidfTextModel

    m = TfidfTextModel(path)
    return np.stack([m.predict(t)[0] for t in texts])


def group_table(df: pd.DataFrame, by: str, models: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by, sort=False):
        row = {by: key, "n": len(g)}
        for m in models:
            row[f"{m} doğruluk"] = (g[f"{m}_tahmin"] == g["label_id"]).mean()
            if g["label_id"].nunique() == 3:
                row[f"{m} makro-F1"] = classification_report(g["label_id"], g[[f"{m}_p{k}" for k in range(3)]].to_numpy(),
                                                              TEXT_CLASSES)["macro_f1"]
        rows.append(row)
    return pd.DataFrame(rows)


def pct(x) -> str:
    return "—" if pd.isna(x) else f"%{100 * x:.0f}"


def to_md(t: pd.DataFrame) -> str:
    cols = list(t.columns)
    head = {"veri": "Veri", "ureten_model": "Yazan model", "makale": "Makale"}
    lines = ["| " + " | ".join(head.get(c, c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in t.iterrows():
        cells = [(f"{r[c]:.2f}" if "F1" in c else pct(r[c])) if ("doğruluk" in c or "F1" in c) and not isinstance(r[c], str)
                 else str(r[c]) for c in cols]
        cells = ["—" if x == "nan" else x for x in cells]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def pick_demo(df: pd.DataFrame, per_class: int = 3) -> None:
    """Doğru ve emin tahmin edilen örneklerden, farklı üretici ve makalelerden demo seti."""
    out_dir = ROOT / "backend" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df["guven"] = df[[f"BERTurk_p{k}" for k in range(3)]].max(axis=1)
    ok = df[(df["BERTurk_tahmin"] == df["label_id"]) & (df["n_words"].astype(int) <= 220)]
    items = []
    for cid, cls in enumerate(TEXT_CLASSES):
        cand = ok[ok["label_id"] == cid].sort_values("guven", ascending=False)
        chosen, seen = [], set()
        for _, r in cand.iterrows():  # önce farklı üretici/makale
            key = (generator_family(r["generator"]), r["source_id"])
            if key[0] in seen and len(seen) < cand["generator"].map(generator_family).nunique():
                continue
            seen.add(key[0])
            chosen.append(r)
            if len(chosen) >= per_class:
                break
        for i, r in enumerate(chosen, 1):
            sid = f"metin-{cls.lower().replace('-', '')}-{i}"
            (out_dir / f"{sid}.txt").write_text(r["text"], encoding="utf-8")
            items.append({"id": sid, "tur": "metin", "dosya": f"{sid}.txt", "gercek_etiket": cls,
                          "baslik": f"{TR[cls]} örneği #{i}", "kaynak": "Türkçe test kümesi",
                          "uretici": r["generator"]})
    man = out_dir / "manifest.json"
    old = json.loads(man.read_text(encoding="utf-8")) if man.exists() else []
    keep = [x for x in old if x.get("tur") != "metin"]  # görsel / PDF örnekleri korunur
    man.write_text(json.dumps(items + keep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Demo örnekleri güncellendi: {len(items)} metin -> {out_dir}")
    print("  Not: Bunlar modelin DOĞRU bildiği örneklerden seçildi; başarı oranı için sonuc.md'deki sayıları kullanın.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--csv", default=None, help="Ayrı test dosyası (all_articles.csv biçiminde)")
    ap.add_argument("--model-dir", default=str(ROOT / "backend" / "models" / "text" / "berturk"))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--demo-ornekleri", action="store_true", help="Doğru tahmin edilen örneklerle demo listesini yenile")
    args = ap.parse_args()

    df, name = load_data(args)
    texts = df["text"].astype(str).tolist()
    print(f"{name}: {len(df)} metin, {df['source_id'].nunique()} makale")
    probs = {}
    model_dir = Path(args.model_dir)
    if (model_dir / "config.json").exists():
        probs["BERTurk"], meta = berturk_probs(texts, model_dir, args.batch_size)
    else:
        sys.exit(f"HATA: BERTurk modeli yok: {model_dir}")
    tp = tfidf_probs(texts, ROOT / "backend" / "models" / "text" / "tfidf" / "model.joblib")
    if tp is not None:
        probs["TF-IDF"] = tp
    models = list(probs)

    for m, p in probs.items():
        df[f"{m}_tahmin"] = p.argmax(1)
        for k in range(3):
            df[f"{m}_p{k}"] = p[:, k]
    df["veri"] = df["source_id"].str.split("::").str[0].map(
        lambda f: "Bizim üretim" if f == "all_articles.csv" else ("Öykü (ek veri)" if "oyku" in f.lower() else f))
    df["makale"] = df["source_id"].str.split("::").str[1].str.slice(0, 55)
    df["ureten_model"] = df["generator"].map(generator_family)
    df["sinif"] = df["label_id"].map(lambda i: TR[TEXT_CLASSES[i]])

    out = ROOT / "reports" / "metin_test" / name
    out.mkdir(parents=True, exist_ok=True)
    md = [f"# Metin modeli test sonuçları — {name}", "",
          f"- Metin sayısı: {len(df)} ({', '.join(f'{TR[c]} {int((df.label_id == i).sum())}' for i, c in enumerate(TEXT_CLASSES))})",
          f"- Makale sayısı: {df['source_id'].nunique()} (eğitimde hiç kullanılmayan makaleler)" if name == "test" else
          f"- Makale sayısı: {df['source_id'].nunique()}",
          f"- BERTurk sürümü: {meta.get('version')}, sıcaklık (kalibrasyon) T={meta.get('temperature', 1):.3f}", ""]
    if name == "val":
        md += ["> Uyarı: doğrulama kümesi eğitimde en iyi turu seçmek ve kalibrasyon için kullanıldı; "
               "bağımsız başarı ölçüsü değildir. Raporda test kümesi sonuçlarını kullanın.", ""]

    print("\n================ GENEL ================")
    md += ["## Genel", "", "| Model | Doğruluk | Makro-F1 | İnsan doğru | Yapay zekâ doğru | Hibrit doğru | Yanlış alarm* | AUROC |",
           "|---|---|---|---|---|---|---|---|"]
    for m, p in probs.items():
        rep = classification_report(df["label_id"], p, TEXT_CLASSES)
        sc = rep["sinif_bazli"]
        md.append(f"| {m} | {pct(rep['accuracy'])} | {rep['macro_f1']:.2f} | {pct(sc['Human']['recall'])} | "
                  f"{pct(sc['AI-Generated']['recall'])} | {pct(sc['Hybrid']['recall'])} | {pct(rep['yanlis_alarm'])} | "
                  f"{rep.get('auroc_ovr_macro', float('nan')):.2f} |")
        print(f"{m:8s} doğruluk={rep['accuracy']:.3f}  makro-F1={rep['macro_f1']:.3f}  "
              f"insan={sc['Human']['recall']:.2f} ai={sc['AI-Generated']['recall']:.2f} hibrit={sc['Hybrid']['recall']:.2f}")
        if m == "BERTurk":
            save_confusion_png(rep, out / "karisiklik.png", f"BERTurk ({name})")
            cm = np.asarray(rep["karisiklik_matrisi"])
    md += ["", "*Yanlış alarm: insan yazısının yapay zekâ ya da hibrit sanılma oranı.", "",
           "### BERTurk karışıklık matrisi (satır = gerçek, sütun = tahmin)", "",
           "| | " + " | ".join(TR[c] for c in TEXT_CLASSES) + " |", "|---|---|---|---|"]
    md += [f"| **{TR[c]}** | " + " | ".join(str(int(v)) for v in cm[i]) + " |" for i, c in enumerate(TEXT_CLASSES)]

    for by, title in (("veri", "Veri kaynağına göre"), ("ureten_model", "Yapay zekâ modeline göre (insan metinleri hariç)"),
                      ("makale", "Makaleye göre")):
        sub = df if by != "ureten_model" else df[df["label_id"] != 0]
        t = group_table(sub, by, models)
        print(f"\n---- {title} ----")
        print(t.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        md += ["", f"## {title}", "", to_md(t)]

    t = df.groupby(["veri", "sinif"]).apply(lambda g: (g["BERTurk_tahmin"] == g["label_id"]).mean(), include_groups=False)
    md += ["", "## BERTurk: veri kaynağı × sınıf (doğru bilme oranı)", "", "| Veri | İnsan | Yapay zekâ | Hibrit |", "|---|---|---|---|"]
    for v in df["veri"].unique():
        md.append(f"| {v} | " + " | ".join(pct(t.get((v, TR[c]), np.nan)) for c in TEXT_CLASSES) + " |")

    keep = ["sample_id", "veri", "makale", "sinif", "ureten_model", "text"] + \
           [c for m in models for c in (f"{m}_tahmin", f"{m}_p0", f"{m}_p1", f"{m}_p2")]
    pred = df[keep].copy()
    for m in models:
        pred[f"{m}_tahmin"] = pred[f"{m}_tahmin"].map(lambda i: TR[TEXT_CLASSES[i]])
        pred[f"{m}_dogru"] = pred[f"{m}_tahmin"] == pred["sinif"]
    pred.to_csv(out / "tahminler.csv", index=False, encoding="utf-8-sig")
    (out / "sonuc.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nRapor: {out / 'sonuc.md'}\nTahminler: {out / 'tahminler.csv'}")

    if args.demo_ornekleri:
        if name != "test":
            print("Demo örnekleri yalnızca test kümesinden seçilir; atlandı.")
        else:
            pick_demo(df)


if __name__ == "__main__":
    main()
