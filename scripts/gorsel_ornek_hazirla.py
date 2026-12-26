r"""
Görsel örnek ADAYLARINI hazırlar (Beren'in bilgisayarında çalışır; torch gerekmez).

Beren'in test kümesinden (dataset_diverse_split/manifest.csv, split == "test") gerçek ve
yapay zekâ görsellerinden çeşitli adaylar seçer ve tek bir klasöre kopyalar:

    gorsel_ornekleri/
        gercek/<dosya>.jpg|png
        yapay/<dosya>.jpg|png
        bilgi.csv      (dosya, etiket, uretici, mimari, kaynak)

Bu klasör sıkıştırılıp Pelin'e gönderilir; Pelin onu training/data/gorsel_ornekleri/ altına koyar
ve gorsel_ornek_ekle.bat ile modelden geçirip demo örneklerine ekler.

Kullanım: scripti görsel projesinin klasörüne (dataset_diverse_split klasörünün bulunduğu yere ya da
bir üst klasöre) koyup çalıştırın. Manifest dosyası otomatik aranır:
    python gorsel_ornek_hazirla.py
Bulamazsa yolunu elle verin:
    python gorsel_ornek_hazirla.py --manifest C:\...\dataset_diverse_split\manifest.csv

Seçim kuralları:
  * Yalnız TEST kümesi (model bu görselleri eğitimde görmedi).
  * Gerçek görsellerde insan yüzü veri setleri (FFHQ, CelebA) atlanır: demoda gerçek kişilerin
    yüzleri gösterilmesin.
  * Yapay zekâ görsellerinde mümkün olduğunca farklı üretici ve mimari seçilir.
  * 5 MB'tan büyük ya da JPEG/PNG olmayan dosyalar atlanır (sitenin yükleme sınırı).
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

MAX_BYTES = 5_000_000
FACE_SOURCES = ("ffhq", "celeba", "face")
JPEG_MAGIC, PNG_MAGIC = b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n"


def image_ok(p: Path) -> bool:
    if not p.is_file() or p.stat().st_size > MAX_BYTES:
        return False
    head = p.read_bytes()[:8]
    return head.startswith(JPEG_MAGIC) or head.startswith(PNG_MAGIC)


SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "dataset_raw", "models", "AppData", "Library"}
REQUIRED = {"path", "label_id", "split"}


def find_manifests(roots: list[Path], max_depth: int = 4) -> list[Path]:
    """manifest.csv dosyalarını arar (görsel klasörlerine inmeden; 180 bin dosyayı taramamak için)."""
    found, seen = [], set()
    for root in roots:
        root = root.resolve()
        for cur, dirs, files in os.walk(root):
            depth = len(Path(cur).relative_to(root).parts)
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".") and not d.endswith("_raw")
                       and depth < max_depth]
            if "manifest.csv" in files:
                p = (Path(cur) / "manifest.csv").resolve()
                if p in seen:
                    continue
                seen.add(p)
                try:
                    with p.open(encoding="utf-8") as f:
                        header = set(next(csv.reader(f), []))
                except (OSError, UnicodeDecodeError):
                    continue
                if REQUIRED <= header:
                    found.append(p)
    # Yayındaki model dataset_diverse_split ile eğitildi; o öncelikli
    return sorted(found, key=lambda p: (p.parent.name != "dataset_diverse_split", str(p)))


def diverse_pick(rows: list[dict], n: int, key, rng: random.Random) -> list[dict]:
    """Her gruptan sırayla birer tane alarak n örnek seçer (çeşitlilik için)."""
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    for g in groups.values():
        rng.shuffle(g)
    order = list(groups)
    rng.shuffle(order)
    out = []
    while len(out) < n and any(groups.values()):
        for g in order:
            if groups[g] and len(out) < n:
                out.append(groups[g].pop())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=None, help="Bölme manifesti (verilmezse otomatik aranır)")
    ap.add_argument("--adet", type=int, default=8, help="Her sınıftan kaç aday (Pelin bunların içinden seçer)")
    ap.add_argument("--cikti", default="gorsel_ornekleri")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    if args.manifest:
        man = Path(args.manifest)
        if not man.is_file():
            raise SystemExit(f"Manifest bulunamadı: {man}")
    else:
        here = Path(__file__).resolve().parent
        cands = find_manifests([here, here.parent]) or find_manifests([Path.cwd()])
        if not cands:
            raise SystemExit(
                "manifest.csv bulunamadı. Scripti dataset_diverse_split klasörünün bulunduğu klasöre koyun\n"
                "ya da yolunu verin: python gorsel_ornek_hazirla.py --manifest <...>\\dataset_diverse_split\\manifest.csv"
            )
        man = cands[0]
        if len(cands) > 1:
            print("Birden fazla manifest bulundu; ilki kullanılıyor (değiştirmek için --manifest):")
            for c in cands:
                print("   ", c)
    print(f"Manifest: {man}")
    base = man.parent
    rows = list(csv.DictReader(man.open(encoding="utf-8")))
    test = [r for r in rows if r.get("split") == "test"]
    if not test:
        raise SystemExit("Manifestte split == 'test' satırı yok.")

    for r in test:
        r["_path"] = (base / r["path"]).resolve()
    real = [r for r in test if str(r.get("label_id")) == "0"
            and not any(f in (r.get("model_name", "") + r.get("real_source", "")).lower() for f in FACE_SOURCES)]
    ai = [r for r in test if str(r.get("label_id")) == "1"]
    real = [r for r in real if image_ok(r["_path"])]
    ai = [r for r in ai if image_ok(r["_path"])]
    print(f"Test kümesi: {len(test)} görsel · uygun aday: {len(real)} gerçek (yüz veri setleri hariç), {len(ai)} yapay")

    rng = random.Random(args.seed)
    pick_real = diverse_pick(real, args.adet, lambda r: r.get("model_name") or r.get("real_source") or "?", rng)
    pick_ai = diverse_pick(ai, args.adet, lambda r: r.get("architecture") or r.get("model_name") or "?", rng)

    out = Path(args.cikti)
    (out / "gercek").mkdir(parents=True, exist_ok=True)
    (out / "yapay").mkdir(parents=True, exist_ok=True)
    info = []
    for folder, label, picks in (("gercek", "Real", pick_real), ("yapay", "AI-Generated", pick_ai)):
        for r in picks:
            src = r["_path"]
            name = f"{(r.get('sha256') or src.stem)[:12]}{src.suffix.lower()}"
            shutil.copy2(src, out / folder / name)
            info.append({"dosya": f"{folder}/{name}", "etiket": label,
                         "uretici": r.get("model_name", ""), "mimari": r.get("architecture", ""),
                         "kaynak": "Community Forensics test kümesi"})
    with (out / "bilgi.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dosya", "etiket", "uretici", "mimari", "kaynak"])
        w.writeheader()
        w.writerows(info)

    print(f"\n{len(pick_real)} gerçek + {len(pick_ai)} yapay aday kopyalandı -> {out.resolve()}")
    for i in info:
        print(f"  {i['etiket']:<13} {i['uretici'] or '-':<30} {i['dosya']}")
    print(f"\n'{out.name}' klasörünü sıkıştırıp (zip) Pelin'e gönderin.")


if __name__ == "__main__":
    main()
