"""
Başka bir üretim hattından gelen veri dosyasını (ör. ekip arkadaşının all_articles.csv'si)
bizim veriyle aynı kalite kurallarına getirir. Pasajlar 3'lü grup hâlinde değerlendirilir
(aynı pasajın human / ai / hybrid satırları).

Çıkarılanlar:
  * İnsan metni PDF artığı olan pasajların TAMAMI: dergi sayfa başlığı / telif satırı,
    dipnot ve kaynakça, İngilizce özet, tablo-sayı yığını (generate_ai_data.looks_like_prose)
  * 'ai' etiketli ama tamamen yeniden yazılmamış satırlar (ai_ratio < 1)
  * Neredeyse insan metniyle aynı ya da neredeyse tamamı AI olan hibritler (oran 0.30-0.80 dışı)
  * Kaynakta olmayan yıl / sayı / atıf ekleyen ya da yabancı alfabe karakteri içeren satırlar

Kullanım:
    python training/text/clean_external.py --input oyku_all_articles.csv --out training/data/generated/ek_oyku.csv
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_ai_data import FIELDS, LanguageChecker, looks_like_prose, rejection_reason  # noqa: E402

HEADER = re.compile(r"Online Journal|Copyright|©|Volume \d+ Issue|Cilt \d+,? Sayı \d+", re.I)
FOOTNOTE = re.compile(r"\byay\.|Yayınları|\bs\. ?\d|http|A\.G\.E|KAYNAKÇA|\bÇev[.:]|Erişim Tarihi", re.I)
ENGLISH = re.compile(r"\b(the|and|of|is|are|which|was|were|this|that|with)\b", re.I)


def human_problem(text: str) -> str:
    if HEADER.search(text):
        return "sayfa başlığı / telif satırı"
    if len(FOOTNOTE.findall(text)) >= 2:
        return "dipnot / kaynakça"
    if len(ENGLISH.findall(text)) >= 4:
        return "İngilizce metin"
    if not looks_like_prose(text):
        return "PDF artığı (sayı/tablo/bozuk satır)"
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hybrid-min", type=float, default=0.30)
    ap.add_argument("--hybrid-max", type=float, default=0.80)
    args = ap.parse_args()

    df = pd.read_csv(args.input, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = set(FIELDS) - set(df.columns)
    if missing:
        sys.exit(f"HATA: eksik sütunlar: {sorted(missing)}")
    df["label"] = df["label"].str.lower().str.strip()
    df["ai_ratio_f"] = pd.to_numeric(df["ai_ratio"], errors="coerce").fillna(0.0)
    # Pasaj kimliği: sample_id'nin etiket kısmı atılmış hâli (ör. 5a0c...-0007-ai-gemma34b -> 5a0c...-0007)
    df["pid"] = df["sample_id"].str.replace(r"-(human|ai|hybrid)(-.*)?$", "", regex=True)
    # Üretici adı tek biçimde: "ollama" + "gemma3:4b" -> "ollama:gemma3:4b"
    plain = (df["label"] != "human") & ~df["generator"].str.contains(":")
    df.loc[plain, "generator"] = df.loc[plain, "generator"] + ":" + df.loc[plain, "model_version"]

    lang = LanguageChecker(None)
    human = df[df["label"] == "human"].set_index("pid")["text"]
    reasons: dict[str, int] = {}

    def drop(reason: str) -> bool:
        reasons[reason] = reasons.get(reason, 0) + 1
        return False

    bad_pid = {pid for pid, t in human.items() if human_problem(t)}
    for pid, t in human.items():
        r = human_problem(t)
        if r:
            reasons[f"pasaj: {r}"] = reasons.get(f"pasaj: {r}", 0) + 1

    def keep(row) -> bool:
        if row["pid"] in bad_pid or row["pid"] not in human.index:
            return False
        if row["label"] == "human":
            return True
        if row["label"] == "ai" and row["ai_ratio_f"] < 1.0:
            return drop("'ai' ama kısmen insan metni")
        if row["label"] == "hybrid" and not args.hybrid_min <= row["ai_ratio_f"] <= args.hybrid_max:
            return drop("hibrit oranı aralık dışı")
        r = rejection_reason(human[row["pid"]], row["text"], lang, check_lang=False)
        return drop(re.sub(r" \[.*", "", r)) if r else True

    out = df[df.apply(keep, axis=1)].copy()
    # Yalnız insan satırı kalan pasajlar da çıkarılır (sınıf dengesi)
    counts = out.groupby("pid")["label"].nunique()
    out = out[out["pid"].isin(counts[counts >= 2].index)]
    out["split"] = "unspecified"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out[FIELDS].to_csv(args.out, index=False, encoding="utf-8-sig")

    print(f"Girdi: {len(df)} satır, {df['pid'].nunique()} pasaj, {df['source'].nunique()} belge")
    print("Çıkarma nedenleri:")
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  {v:4d}  {k}")
    print(f"Çıktı: {len(out)} satır, {out['pid'].nunique()} pasaj -> {args.out}")
    print(out["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
