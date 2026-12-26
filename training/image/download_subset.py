"""
AIGC-Detection-Benchmark veri setinden dengeli bir alt küme indirir (SRS 2.3.1, kaynak [15]).

Veri setinin tamamı ~32 GB'tır (60 parquet parçası, ~125 bin görsel). Pilot eğitim
için tamamını indirmek gerekmez: her parçadan rastgele seçilen satır gruplarını
(~100 görsel) HTTP aralık isteğiyle okuruz. Parçalar farklı üreticileri içerdiği
için 60 parçaya yayılmak üretici çeşitliliğini sağlar.

Görseller YENİDEN KODLANMADAN (özgün PNG/JPEG baytlarıyla) kaydedilir; yeniden
sıkıştırma, gerçek ve üretilmiş görseller arasında yapay farklar yaratabilirdi.

Kullanım:
    python training/image/download_subset.py --total 6000
    python training/image/download_subset.py --total 6000 --holdout-generators Midjourney,SDXL
Çıktı:
    training/data/images/{Real,AI-Generated}/*.png|jpg  +  manifest.csv  +  summary.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

GENERATORS = ["Real", "ADM", "BigGAN", "CycleGAN", "DALLE2", "GauGAN", "GLIDE", "Midjourney", "ProGAN", "SD14",
              "SD15", "SDXL", "StarGAN", "StyleGAN", "StyleGAN2", "VQDM", "WhichFaceIsReal", "Wukong"]
LABELS = ["Real", "AI-Generated"]  # veri setinde 0 = real, 1 = fake


def sniff_ext(b: bytes) -> str | None:
    if b[:3] == b"\xff\xd8\xff":
        return "jpg"
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    return None


def assign_splits(rows: list[dict], seed: int, val: float, test: float, holdout: set[str]) -> None:
    """(etiket, üretici) katmanlarında %70/%15/%15 bölme; ayrılan üreticiler test_unseen'e."""
    rng = np.random.default_rng(seed)
    strata = defaultdict(list)
    for r in rows:
        if r["generator"] in holdout:
            r["split"] = "test_unseen"
        else:
            strata[(r["label"], r["generator"])].append(r)
    for items in strata.values():
        idx = rng.permutation(len(items))
        n_test, n_val = round(len(items) * test), round(len(items) * val)
        for k, i in enumerate(idx):
            items[i]["split"] = "test" if k < n_test else ("val" if k < n_test + n_val else "train")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="TheKernel01/AIGC-Detection-Benchmark")
    ap.add_argument("--out", default=str(common.DATA_DIR / "images"))
    ap.add_argument("--total", type=int, default=6000, help="Toplam görsel (yarısı Real, yarısı AI)")
    ap.add_argument("--groups-per-shard", type=int, default=1, help="Her parquet parçasından okunacak satır grubu (~100 görsel)")
    ap.add_argument("--yes", action="store_true", help="İndirme boyutu onayını sorma")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--holdout-generators", default="", help="Virgülle ayrılmış; eğitimde hiç görülmeyecek üreticiler")
    args = ap.parse_args()

    try:
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem
    except ImportError:
        sys.exit("Gerekli paketler eksik:  pip install pyarrow huggingface_hub")

    out = Path(args.out)
    for lab in LABELS:
        (out / lab).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{args.repo}/data/*.parquet"))
    if not files:
        sys.exit("Parquet dosyaları bulunamadı. İnternet bağlantısını ve depo adını kontrol edin.")
    rng.shuffle(files)

    # İndirme boyutu tahmini: yalnız parquet üst verisi okunur (birkaç KB)
    with fs.open(files[0], "rb") as fh:
        meta = pq.ParquetFile(fh).metadata
    rg_rows = meta.row_group(0).num_rows
    rg_mb = meta.row_group(0).total_byte_size / 1e6
    n_groups = min(len(files) * args.groups_per_shard, math.ceil(args.total / max(rg_rows, 1)) * 2)
    print(f"Satır grubu: ~{rg_rows} görsel, ~{rg_mb:.0f} MB. Tahmini indirme: ~{n_groups * rg_mb / 1000:.1f} GB "
          f"(en çok {len(files) * args.groups_per_shard} grup).")
    if rg_mb > 300:
        print("UYARI: satır grupları beklenenden büyük; indirme uzun sürebilir. --total değerini düşürmeyi düşünün.")
    if not args.yes and input("Devam edilsin mi? [e/h] ").strip().lower() not in ("e", "evet", "y", "yes"):
        sys.exit("İptal edildi.")
    quota = {0: args.total // 2, 1: args.total - args.total // 2}
    per_file_cap = math.ceil(args.total / len(files)) * 2
    saved = Counter()
    seen_md5: set[str] = set()
    rows: list[dict] = []
    print(f"{len(files)} parça bulundu. Hedef: {quota[0]} Real + {quota[1]} AI-Generated")

    for fi, path in enumerate(files):
        if all(saved[k] >= quota[k] for k in quota):
            break
        shard = Path(path).stem
        taken_here = 0
        try:
            with fs.open(path, "rb") as fh:
                pf = pq.ParquetFile(fh)
                groups = rng.choice(pf.num_row_groups, size=min(args.groups_per_shard, pf.num_row_groups), replace=False)
                for g in groups:
                    table = pf.read_row_group(int(g), columns=["image", "label", "generator"])
                    for k, rec in enumerate(table.to_pylist()):
                        lab, gen = int(rec["label"]), int(rec["generator"])
                        if saved[lab] >= quota[lab] or taken_here >= per_file_cap:
                            continue
                        data = (rec["image"] or {}).get("bytes")
                        ext = sniff_ext(data or b"")
                        if ext is None:
                            continue
                        md5 = hashlib.md5(data).hexdigest()
                        if md5 in seen_md5:  # birebir tekrarları ayıkla
                            continue
                        try:
                            w, h = Image.open(io.BytesIO(data)).size
                        except Exception:
                            continue
                        seen_md5.add(md5)
                        gen_name = GENERATORS[gen] if gen < len(GENERATORS) else str(gen)
                        rel = f"{LABELS[lab]}/{gen_name}_{shard[-14:-9]}_{int(g):03d}_{k:04d}.{ext}"
                        (out / rel).write_bytes(data)
                        rows.append({"path": rel, "label": LABELS[lab], "label_id": lab, "generator": gen_name,
                                     "md5": md5, "shard": shard, "width": w, "height": h})
                        saved[lab] += 1
                        taken_here += 1
        except Exception as exc:  # ağ hatası vb.: o parçayı atla
            print(f"  ! {shard} okunamadı: {exc}")
            continue
        print(f"[{fi + 1}/{len(files)}] {shard}: +{taken_here}  toplam Real={saved[0]} AI={saved[1]}")

    holdout = {g.strip() for g in args.holdout_generators.split(",") if g.strip()}
    assign_splits(rows, args.seed, args.val, args.test, holdout)
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = {
        "toplam": len(rows),
        "kume_etiket": {s: dict(Counter(r["label"] for r in rows if r["split"] == s)) for s in ("train", "val", "test", "test_unseen")},
        "uretici": dict(Counter(r["generator"] for r in rows)),
        "ayrilan_ureticiler": sorted(holdout),
        "seed": args.seed,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Kaydedildi: {out.resolve()}")


if __name__ == "__main__":
    main()
