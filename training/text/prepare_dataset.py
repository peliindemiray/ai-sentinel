"""
Türkçe metin veri setini eğitime hazırlar (SRS 2.1, 2.1.1).

Girdi : veri üretim aracının çıktısı  output/all_articles.csv
        (sütunlar: sample_id, source_id, text, label, ai_ratio, generator, model_version, domain, ...)
Çıktı : training/data/text/{train,val,test}.csv  +  summary.json

Yapılanlar
1. İşlem türü etiketleri SRS tablosuna göre 3 sınıfa eşlenir:
     original_article            -> Human
     paragraph_rewrite           -> AI-Generated
     full_article_rewrite        -> AI-Generated
     single_paragraph_in_article -> Hybrid
     sentence_rewrite            -> ai_ratio = 1 ise AI-Generated, 0 < ai_ratio < 1 ise Hybrid
2. Özgün makaleler ayrıca paragraflara bölünüp paragraf düzeyinde Human örnekleri
   üretilir (paragraf uzunluğundaki AI örnekleriyle uzunluk dengesi için).
3. Görsel yer tutucuları temizlenir, boş/çok kısa ve birebir tekrarlanan metinler çıkarılır.
   Aynı metin farklı sınıflarda görünürse (ör. model metni hiç değiştirmemiş) yeniden yazım çıkarılır.
4. Veri sızıntısını önlemek için bölme KAYNAK BAZLIDIR: aynı source_id'den türeyen
   bütün örnekler aynı kümeye (train/val/test) düşer. Oran %70/%15/%15.

Kullanım (proje kök klasöründe):
    python training/text/prepare_dataset.py --input "C:/.../output/all_articles.csv"
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402,F401  (backend yolunu ekler)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app.ml.labels import TEXT_CLASSES  # noqa: E402

LABEL_MAP = {
    "original_article": "Human",
    "paragraph_rewrite": "AI-Generated",
    "full_article_rewrite": "AI-Generated",
    "single_paragraph_in_article": "Hybrid",
    "sentence_rewrite": "AUTO",  # ai_ratio'ya göre
    # generate_ai_data.py ve Öykü'nün veri seti biçimi
    "human": "Human",
    "ai": "AI-Generated",
    "hybrid": "Hybrid",
}
# Test/deneme modunda üretilmiş yer tutucu satırlar (gerçek model çıktısı değil): eğitime ALINMAZ
PLACEHOLDER_RE = r"^\[Yerel_Model_[A-Z]|\(değiştirildi\)\s*$"
DEFAULT_STRIP = r"\[[^\]\n]{0,120}\.(?:png|jpe?g|gif|bmp|webp|emf|wmf)[^\]\n]{0,40}\]|<[^>\n]{0,120}\.(?:png|jpe?g|gif|bmp|webp)[^>\n]{0,40}>"


def map_label(row) -> str | None:
    lab = str(row["label"]).strip()
    target = LABEL_MAP.get(lab)
    if target != "AUTO":
        return target
    r = row.get("ai_ratio")
    try:
        r = float(r)
    except (TypeError, ValueError):
        return "Hybrid"
    if r >= 0.999:
        return "AI-Generated"
    if r <= 0.001:
        return None  # hiç yeniden yazılmamış ara durum: belirsiz, çıkar
    return "Hybrid"


def norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def split_paragraphs(text: str, min_words: int) -> list[str]:
    parts = re.split(r"\n\s*\n|\r\n\s*\r\n", text)
    if len(parts) <= 1:  # boş satır yoksa tek satır sonlarını dene
        parts = text.splitlines()
    return [p.strip() for p in parts if len(p.split()) >= min_words]


def group_split(df: pd.DataFrame, seed: int, val_frac: float, test_frac: float, forced_test: set,
                by: str = "belge") -> pd.Series:
    """Belgeleri (_grp: belge adı; dosyadan bağımsız) karıştırıp %70/%15/%15 kümelere atar.

    by="belge": oranlar BELGE sayısına uygulanır (test ve doğrulamada daha çok, daha çeşitli makale olur;
                 sabit test belgeleri test kotasına sayılır).
    by="satir": oranlar örnek (satır) sayısına uygulanır (eski davranış; büyük birkaç makale testi doldurabilir).
    """
    rng = np.random.default_rng(seed)
    sizes = df.groupby("_grp").size()
    sources = [s for s in sizes.index if s not in forced_test]
    rng.shuffle(sources)
    assign = {s: "test" for s in forced_test}
    if by == "belge":
        n = len(sources) + len(forced_test)
        n_test = max(int(round(test_frac * n)) - len(forced_test), 0)
        n_val = int(round(val_frac * n))
        for i, s in enumerate(sources):
            assign[s] = "test" if i < n_test else ("val" if i < n_test + n_val else "train")
        return df["_grp"].map(assign)
    total = sizes.sum()
    test_n = sum(sizes[s] for s in forced_test)
    val_n = 0
    for s in sources:
        if test_n < test_frac * total:
            assign[s] = "test"
            test_n += sizes[s]
        elif val_n < val_frac * total:
            assign[s] = "val"
            val_n += sizes[s]
        else:
            assign[s] = "train"
    return df["_grp"].map(assign)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, nargs="+", help="all_articles.csv (birden fazla dosya verilebilir)")
    ap.add_argument("--out", default=str(common.DATA_DIR / "text"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--min-words", type=int, default=20, help="Bundan kısa örnekler çıkarılır")
    ap.add_argument("--para-min-words", type=int, default=30, help="Human paragraf örnekleri için alt sınır")
    ap.add_argument("--no-human-paragraphs", action="store_true", help="Özgün makaleleri paragraflara bölme")
    ap.add_argument("--strip-pattern", default=DEFAULT_STRIP, help="Metinden silinecek görsel yer tutucu regex'i")
    ap.add_argument("--unseen-generator", default=None, help="Bu üreticinin örnekleri ayrı test_unseen.csv'ye ayrılır")
    ap.add_argument("--sabit-test", nargs="*", default=[],
                    help="Bu dosyalardaki belgeler HER ZAMAN test kümesine konur (ör. farklı yöntemle üretilmiş dış veri)")
    ap.add_argument("--haric-listesi", default=None,
                    help="Tamamen çıkarılacak belgeler (varsayılan: training/data/haric_belgeler.txt)")
    ap.add_argument("--sabit-test-listesi", default=None,
                    help="Her zaman testte kalacak belge adları (varsayılan: training/data/sabit_test_belgeleri.txt)")
    ap.add_argument("--bolme", default="belge", choices=["belge", "satir"],
                    help="Oranlar belge sayısına mı (varsayılan) satır sayısına mı uygulanır")
    ap.add_argument("--group-by", default="auto", choices=["auto", "source", "source_id"],
                    help="Sızıntıyı önlemek için aynı gruptaki örnekler aynı kümeye düşer (auto: varsa PDF/belge adı)")
    args = ap.parse_args()

    # Windows komut satırı joker karakterleri açmaz: "ek_*.csv" burada genişletilir
    paths = []
    for pattern in args.input:
        matches = sorted(glob.glob(pattern))
        if matches:
            paths += matches
        elif not any(ch in pattern for ch in "*?"):
            paths.append(pattern)
    # Yedek / reddedilen dosyalar (ör. ek_cumle_eski_123.csv, *_reddedilen.csv) eğitime girmez
    skipped = [p for p in paths if "_eski_" in Path(p).name or "_reddedilen" in Path(p).name]
    if skipped:
        print("Atlanan yedek/reddedilen dosyalar:", ", ".join(Path(p).name for p in skipped))
    args.input = [p for p in paths if p not in skipped]
    print("Girdi dosyaları:", ", ".join(Path(p).name for p in args.input))
    frames = []
    for path in args.input:
        f = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        f["_file"] = Path(path).name
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    required = {"text", "label", "source_id"}
    missing = required - set(df.columns)
    if missing:
        sys.exit(f"HATA: CSV'de şu sütunlar yok: {missing}. Bulunan sütunlar: {list(df.columns)}")
    for col in ("sample_id", "generator", "domain", "ai_ratio", "model_version"):
        if col not in df.columns:
            df[col] = ""
    if "source" not in df.columns:
        df["source"] = ""
    use_source = args.group_by == "source" or (args.group_by == "auto" and (df["source"] != "").all())
    # Grup: aynı belgeden (PDF) gelen bütün örnekler aynı kümeye düşer; yoksa source_id
    df["source_id"] = df["_file"] + "::" + (df["source"] if use_source else df["source_id"]).astype(str)
    # Bölme grubu belge adıdır: aynı makaleden farklı dosyalarda gelen örnekler (ör. ek_cumle.csv) aynı kümeye düşer
    df["_grp"] = df["source"].astype(str) if use_source else df["source_id"]

    n_raw = len(df)
    report = {"girdi_satir": n_raw, "girdi_dosyalari": args.input, "gruplama": "belge (source)" if use_source else "source_id"}

    # ChatGPT sonrası (Aralık 2022 ve sonrası) yayımlanan makaleler insan sınıfına giremez: bu belgelerin TÜM satırları
    # (insan + onlardan üretilen yapay zekâ/hibrit) çıkarılır. Liste: training/data/haric_belgeler.txt
    excl_file = Path(args.haric_listesi) if args.haric_listesi else common.DATA_DIR / "haric_belgeler.txt"
    report["haric_belgeler"] = []
    if excl_file.is_file():
        pats = [ln.split("#")[0].strip() for ln in excl_file.read_text(encoding="utf-8-sig").splitlines()]
        pats = [pt for pt in pats if pt]
        names = set(df["_grp"].astype(str))
        hits = sorted(g for g in names if any(pt.casefold() in g.casefold() for pt in pats))
        missing = [pt for pt in pats if not any(pt.casefold() in g.casefold() for g in names)]
        drop = df["_grp"].astype(str).isin(hits)
        print(f"{excl_file.name}: {len(hits)} belge ({int(drop.sum())} satır) çıkarıldı.")
        if missing:
            print(f"  Uyarı: eşleşmeyen satırlar: {missing}")
        report["haric_belgeler"] = hits
        report["cikarilan_haric"] = int(drop.sum())
        df = df[~drop].copy()

    placeholder = df["text"].str.contains(PLACEHOLDER_RE, regex=True)
    if placeholder.any():
        print(f"UYARI: {int(placeholder.sum())} satır yer tutucu metin içeriyor ('[Yerel_Model_..]' / '(değiştirildi)'). "
              "Bunlar gerçek yapay zekâ çıktısı değil; çıkarıldı. Gerçek örnekler için generate_ai_data.py kullanın.")
    report["cikarilan_yer_tutucu"] = int(placeholder.sum())
    df = df[~placeholder].copy()

    unknown = sorted(set(df["label"]) - set(LABEL_MAP))
    if unknown:
        print(f"UYARI: tanınmayan etiketler çıkarıldı: {unknown}")
    df["sinif"] = df.apply(map_label, axis=1)
    report["etiketi_eslenemeyen"] = int(df["sinif"].isna().sum())
    df = df[df["sinif"].notna()].copy()
    df["sample_type"] = df["label"]

    if args.strip_pattern:
        hits = df["text"].str.count(args.strip_pattern, flags=re.IGNORECASE).sum()
        df["text"] = df["text"].str.replace(args.strip_pattern, " ", regex=True, flags=re.IGNORECASE)
        report["temizlenen_yer_tutucu"] = int(hits)

    # 2) Özgün makalelerden paragraf düzeyinde Human örnekleri
    extra = []
    if not args.no_human_paragraphs:
        for _, row in df[df["label"] == "original_article"].iterrows():
            for i, para in enumerate(split_paragraphs(row["text"], args.para_min_words)):
                r = row.copy()
                r["text"], r["sample_type"], r["sample_id"] = para, "original_paragraph", f"{row['sample_id']}_p{i}"
                extra.append(r)
    if extra:
        df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)
    report["eklenen_human_paragraf"] = len(extra)

    # 3) Temizlik
    df["text"] = df["text"].map(norm_ws)
    df["n_words"] = df["text"].str.split().map(len)
    short = df["n_words"] < args.min_words
    report["cikarilan_kisa"] = int(short.sum())
    df = df[~short].copy()

    df["h"] = df["text"].map(lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest())
    conflict_hashes = df.groupby("h")["sinif"].nunique()
    conflict_hashes = set(conflict_hashes[conflict_hashes > 1].index)
    conflicted = df["h"].isin(conflict_hashes) & (df["sinif"] != "Human")
    report["cikarilan_celiskili"] = int(conflicted.sum())
    df = df[~conflicted]
    before = len(df)
    df = df.drop_duplicates("h")
    report["cikarilan_tekrar"] = before - len(df)

    # 4) Kaynak bazlı bölme
    unseen = pd.DataFrame()
    if args.unseen_generator:
        # Bu üreticinin örnekleri eğitimde HİÇ kullanılmaz. Sızıntı olmasın diye yalnız TEST kümesine düşen
        # belgelerdeki örnekleri tutulur; test belgelerinin Human örnekleriyle birlikte test_unseen.csv olur.
        mask = df["generator"].str.lower() == args.unseen_generator.lower()
        if not mask.any():
            sys.exit(f"HATA: '{args.unseen_generator}' üreticisi bulunamadı. Mevcut: {sorted(df['generator'].unique())}")
        unseen = df[mask].copy()
        df = df[~mask].copy()
    sabit = {Path(m).name for pat in args.sabit_test for m in (glob.glob(pat) or [pat])}
    forced = set(df.loc[df["_file"].isin(sabit), "_grp"])
    if forced:
        print(f"Sabit test belgeleri ({', '.join(sorted(sabit))}): {len(forced)} belge her zaman test kümesinde.")
    # Önceki testlerin belgeleri test kümesinde kalır (sonuçlar karşılaştırılabilir olsun, test PDF'leri ve
    # demo örnekleri eğitime sızmasın). Liste: training/data/sabit_test_belgeleri.txt (her satır: belge adının bir parçası)
    keep_file = Path(args.sabit_test_listesi) if args.sabit_test_listesi else common.DATA_DIR / "sabit_test_belgeleri.txt"
    if keep_file.is_file():
        pats = [ln.strip() for ln in keep_file.read_text(encoding="utf-8-sig").splitlines()
                if ln.strip() and not ln.lstrip().startswith("#")]
        names = set(df["_grp"].astype(str))
        hits = {g for g in names for pt in pats if pt.casefold() in g.casefold()}
        missing = [pt for pt in pats if not any(pt.casefold() in g.casefold() for g in names)]
        if hits:
            print(f"{keep_file.name}: {len(hits)} belge her zaman test kümesinde.")
        if missing:
            print(f"  Uyarı: eşleşmeyen satırlar: {missing}")
        forced |= hits
    report["sabit_test_belgeleri"] = sorted(forced)
    df["split"] = group_split(df, args.seed, args.val, args.test, forced, by=args.bolme)
    report["bolme"] = args.bolme
    df["label_id"] = df["sinif"].map({c: i for i, c in enumerate(TEXT_CLASSES)})
    if len(unseen):
        test_groups = set(df.loc[df["split"] == "test", "_grp"])
        kept = unseen[unseen["_grp"].isin(test_groups)]
        report["gorulmemis_uretici_atilan"] = int(len(unseen) - len(kept))
        print(f"Görülmemiş üretici testi: {len(kept)} örnek test belgelerinde (eğitim belgelerindeki "
              f"{len(unseen) - len(kept)} örnek sızıntı olmasın diye kullanılmadı).")
        if len(kept) == 0:
            print("UYARI: Bu üreticinin hiç örneği test belgelerine düşmedi; daha fazla veri üretin veya --seed değiştirin.")
        unseen = pd.concat([kept, df[(df["split"] == "test") & (df["sinif"] == "Human")]], ignore_index=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["sample_id", "source_id", "text", "sinif", "label_id", "sample_type", "generator", "domain", "n_words"]
    for split in ("train", "val", "test"):
        df[df["split"] == split][cols].rename(columns={"sinif": "label"}).to_csv(out / f"{split}.csv", index=False, encoding="utf-8")
    if len(unseen):
        unseen["label_id"] = unseen["sinif"].map({c: i for i, c in enumerate(TEXT_CLASSES)})
        unseen[cols].rename(columns={"sinif": "label"}).to_csv(out / "test_unseen.csv", index=False, encoding="utf-8")

    # Özet
    counts = df.groupby(["split", "sinif"]).size().unstack(fill_value=0).reindex(columns=TEXT_CLASSES, fill_value=0)
    lengths = df.groupby("sinif")["n_words"].agg(["mean", "median", "min", "max"]).round(1)
    report.update({
        "seed": args.seed,
        "kaynak_sayisi": {s: int(df[df["split"] == s]["_grp"].nunique()) for s in ("train", "val", "test")},
        "sinif_dagilimi": {s: {c: int(counts.loc[s, c]) if s in counts.index else 0 for c in TEXT_CLASSES} for s in ("train", "val", "test")},
        "uzunluk_sozcuk": lengths.to_dict(orient="index"),
        "ornek_turu_dagilimi": df["sample_type"].value_counts().to_dict(),
        "test_unseen": int(len(unseen)),
    })
    (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    print("\nSınıf dağılımı (satır = küme):")
    print(counts.to_string())
    print("\nKaynak (makale) sayısı:", report["kaynak_sayisi"])
    print("\nSınıf başına sözcük uzunluğu:")
    print(lengths.to_string())
    m = lengths["mean"]
    if m.max() > 2 * max(m.min(), 1):
        print("\nUYARI: Sınıfların ortalama uzunlukları çok farklı. Model uzunluğu ipucu olarak öğrenebilir; "
              "raporda sınırlılık olarak belirtin veya veri üretiminde uzunlukları dengeleyin.")
    if (counts.min(axis=1) < 5).any():
        print("\nUYARI: Bazı kümelerde bir sınıftan 5'ten az örnek var. Daha fazla makale üretin.")
    print(f"\nKaydedildi: {out.resolve()}  (train/val/test.csv, summary.json)")
    print("Çıkarılanlar:", {k: v for k, v in report.items() if k.startswith("cikarilan") or k == "etiketi_eslenemeyen"})


if __name__ == "__main__":
    main()
