"""
DergiPark'tan "sayının tamamı" olarak indirilen PDF'leri makalelere böler; yalnız Türkçe makaleleri
ayrı PDF olarak kaydeder. (Tek PDF'te birden çok makale olursa veri üretimi ilk "Kaynakça"da keser.)

Makale sınırları şu sırayla bulunur:
  1. Sayfa başlıklarındaki sayfa aralığı ("2019, 6(2), 65-74" -> 65-74): aynı aralığı taşıyan ardışık sayfalar bir makaledir
  2. Bulunamazsa PDF yer imleri (bookmark)

Kullanım:
    python scripts/dergi_bol.py "İndirilenler/Dosya.pdf" --ad HacettepeHemsirelik_2019 --cikti training/data/kendi_metinlerimiz
"""
from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
RANGE = re.compile(r"(?<![\d.])(\d{1,4})\s*[-–]\s*(\d{1,4})(?![\d.])")
TR_WORDS = re.compile(r"\b(ve|bir|bu|ile|için|olarak|olan|da|de|çalışma|araştırma|göre|ise)\b", re.I)
EN_WORDS = re.compile(r"\b(the|and|of|to|in|is|are|was|were|this|that|with)\b", re.I)


def open_pdf(path: Path):
    """(sayfa_sayısı, sayfa_metni(i), yer_imleri, kaydet(baş, son, hedef)) döndürür; PyMuPDF yoksa pypdf."""
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(path)
        marks = [(t, p - 1) for lvl, t, p in doc.get_toc() if lvl == 1]

        def save(a, b, out):
            new = fitz.open()
            new.insert_pdf(doc, from_page=a, to_page=b)
            new.save(out, garbage=3, deflate=True)

        return len(doc), lambda i: doc[i].get_text(), marks, save
    except ImportError:
        import pypdf

        r = pypdf.PdfReader(str(path))
        marks = []
        for x in r.outline or []:
            if not isinstance(x, list):
                try:
                    marks.append((x.title, r.get_destination_page_number(x)))
                except Exception:
                    pass

        def save(a, b, out):
            w = pypdf.PdfWriter()
            for i in range(a, b + 1):
                w.add_page(r.pages[i])
            w.compress_identical_objects()
            with open(out, "wb") as f:
                w.write(f)

        def text(i):
            try:
                return r.pages[i].extract_text() or ""
            except Exception:
                return ""

        return len(r.pages), text, marks, save


def find_articles(n: int, text, marks) -> list[tuple[int, int, str]]:
    keys = []
    for i in range(n):
        k = None
        for m in RANGE.finditer(text(i)[:400]):
            a, b = int(m.group(1)), int(m.group(2))
            if 0 < b - a < 80 and not 1900 <= a <= 2100:
                k = f"{a}-{b}"
                break
        keys.append(k)
    groups: list[list] = []
    for i, k in enumerate(keys):
        if k and groups and groups[-1][2] == k and groups[-1][1] >= i - 2:
            groups[-1][1] = i
        elif k:
            groups.append([i, i, k])
    found = [(a, b, k) for a, b, k in groups if b - a >= 2]
    if len(found) >= 2:
        return found
    # Yedek: yer imleri ("01-766503__" gibi makale başına bir kayıt)
    starts = [p for _, p in marks if p is not None]
    starts = sorted(set(s for s in starts if s > 0))
    return [(s, (starts[j + 1] - 1 if j + 1 < len(starts) else n - 1), f"s{s + 1}") for j, s in enumerate(starts)
            if (starts[j + 1] if j + 1 < len(starts) else n) - s >= 3]


def is_turkish(t: str) -> bool:
    tr, en = len(TR_WORDS.findall(t)), len(EN_WORDS.findall(t))
    return tr > en and tr >= 30  # İngilizce özet ve kaynakça olan Türkçe makaleler de geçsin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", nargs="+")
    ap.add_argument("--ad", action="append", default=[], help="Her PDF için kısa ad (sırayla); verilmezse dosya adı")
    ap.add_argument("--cikti", default=str(Path(__file__).resolve().parents[1] / "training" / "data" / "kendi_metinlerimiz"))
    args = ap.parse_args()
    out_dir = Path(args.cikti)
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for j, pdf in enumerate(args.pdf):
        path = Path(pdf)
        name = args.ad[j] if j < len(args.ad) else re.sub(r"[^\w-]+", "_", path.stem)
        n, text, marks, save = open_pdf(path)
        arts = find_articles(n, text, marks)
        kept = 0
        for a, b, k in arts:
            body = " ".join(text(i) for i in range(a, b + 1))
            if not is_turkish(body):
                continue
            out = out_dir / f"{name}_{k}.pdf"
            save(a, b, out)
            kept += 1
        total += kept
        print(f"{path.name}: {n} sayfa, {len(arts)} makale bulundu, {kept} Türkçe makale kaydedildi ({name}_*.pdf)")
    print(f"Toplam {total} makale -> {out_dir}")


if __name__ == "__main__":
    main()
