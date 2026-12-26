"""
Demo ve "Örnek analizler" (FR-17) için TEST kümesinden örnek seçer.

Neden test kümesi? Demo'da modelin eğitimde gördüğü bir örneği göstermek
yanıltıcı olur. Örnekler gerçek etiketleriyle birlikte saklanır; arayüz
tahmini ve gerçek etiketi yan yana gösterir.

Ayrıca karışık içerikli bir demo PDF'i oluşturur: 1 Human + 1 AI paragrafı
ve 1 gerçek + 1 AI görsel (PDF analizinde bileşen bazlı sonuçları göstermek için).

Kullanım (modeller eğitildikten sonra):
    python scripts/export_demo_samples.py --per-class 2
Çıktı: backend/samples/  (manifest.json, metin-*.txt, gorsel-*.png/jpg, ornek-belge.pdf)
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.ml.labels import IMAGE_CLASSES, TEXT_CLASSES  # noqa: E402

TEXT_DIR = ROOT / "training" / "data" / "text"
IMG_DIR = ROOT / "training" / "data" / "images"
OUT = ROOT / "backend" / "samples"
TR = {"Human": "İnsan yazımı", "AI-Generated": "Yapay zekâ üretimi", "Hybrid": "Hibrit", "Real": "Gerçek"}


def pick_texts(per_class: int, rng, max_words: int) -> list[dict]:
    path = TEXT_DIR / "test.csv"
    if not path.exists():
        print("! training/data/text/test.csv yok; metin örneği atlandı")
        return []
    with open(path, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if int(r["n_words"]) <= max_words]
    out = []
    for cls in TEXT_CLASSES:
        cands = [r for r in rows if r["label"] == cls]
        # Üretici ve makale çeşitliliği: her turda farklı üretici/belgeden birer örnek
        groups: dict[str, list] = {}
        for r in cands:
            gen = r.get("generator") or ""
            family = gen.split(":")[1] if gen.startswith("ollama:") else gen.split(":")[0]  # gemma3 / qwen3 / gemini
            groups.setdefault(family, []).append(r)
        for g in groups.values():
            rng.shuffle(g)
        chosen, used_src = [], set()
        while len(chosen) < min(per_class, len(cands)):
            for g in sorted(groups, key=lambda k: len(groups[k])):
                pool = groups[g]
                pick = next((r for r in pool if r["source_id"] not in used_src), pool[0] if pool else None)
                if pick is None or len(chosen) >= per_class:
                    continue
                pool.remove(pick)
                chosen.append(pick)
                used_src.add(pick["source_id"])
                if len(used_src) >= len({r["source_id"] for r in cands}):
                    used_src.clear()
        for i, r in enumerate(chosen, 1):
            sid = f"metin-{cls.lower().replace('-', '')}-{i}"
            (OUT / f"{sid}.txt").write_text(r["text"], encoding="utf-8")
            out.append({"id": sid, "tur": "metin", "dosya": f"{sid}.txt", "gercek_etiket": cls,
                        "baslik": f"{TR[cls]} örneği #{i}", "kaynak": "Türkçe test kümesi", "uretici": r.get("generator")})
    return out


def pick_images(per_class: int, rng) -> list[dict]:
    path = IMG_DIR / "manifest.csv"
    if not path.exists():
        print("! training/data/images/manifest.csv yok; görsel örneği atlandı")
        return []
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test" and int(r["width"]) >= 128]
    out = []
    for cls in IMAGE_CLASSES:
        cands = [r for r in rows if r["label"] == cls]
        for i, r in enumerate(rng.sample(cands, min(per_class, len(cands))), 1):
            ext = Path(r["path"]).suffix
            sid = f"gorsel-{cls.lower().replace('-', '')}-{i}"
            shutil.copy(IMG_DIR / r["path"], OUT / f"{sid}{ext}")
            out.append({"id": sid, "tur": "gorsel", "dosya": f"{sid}{ext}", "gercek_etiket": cls,
                        "baslik": f"{TR[cls]} görsel #{i}" + (f" ({r['generator']})" if cls != "Real" else ""),
                        "kaynak": "AIGC-Detection-Benchmark test kümesi", "uretici": r["generator"]})
    return out


def make_pdf(texts: list[dict], images: list[dict]) -> dict | None:
    """İki sayfalık karışık demo PDF'i (reportlab, DejaVu yazı tipi)."""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer
    except ImportError:
        return None
    human = next((t for t in texts if t["gercek_etiket"] == "Human"), None)
    ai = next((t for t in texts if t["gercek_etiket"] == "AI-Generated"), None)
    real = next((i for i in images if i["gercek_etiket"] == "Real"), None)
    fake = next((i for i in images if i["gercek_etiket"] == "AI-Generated"), None)
    if not (human and ai):
        return None
    fonts = ROOT / "backend" / "app" / "assets" / "fonts"
    pdfmetrics.registerFont(TTFont("DejaVu", str(fonts / "DejaVuSans.ttf")))
    st = ParagraphStyle("b", fontName="DejaVu", fontSize=11, leading=15)
    h = ParagraphStyle("h", fontName="DejaVu", fontSize=15, leading=19, spaceAfter=8)
    story = [Paragraph("AI Sentinel — Demo Belgesi", h)]
    story.append(Paragraph(escape((OUT / human["dosya"]).read_text(encoding="utf-8")), st))
    if real:
        story += [Spacer(1, 6 * mm), Image(str(OUT / real["dosya"]), width=70 * mm, height=70 * mm, kind="proportional")]
    story.append(PageBreak())
    story.append(Paragraph(escape((OUT / ai["dosya"]).read_text(encoding="utf-8")), st))
    if fake:
        story += [Spacer(1, 6 * mm), Image(str(OUT / fake["dosya"]), width=70 * mm, height=70 * mm, kind="proportional")]
    SimpleDocTemplate(str(OUT / "ornek-belge.pdf"), pagesize=A4).build(story)
    parts = ["S1: Human metin" + (" + Real görsel" if real else ""), "S2: AI metin" + (" + AI görsel" if fake else "")]
    return {"id": "pdf-karisik-1", "tur": "pdf", "dosya": "ornek-belge.pdf", "gercek_etiket": " | ".join(parts),
            "baslik": "Karışık içerikli demo PDF'i (2 sayfa)", "kaynak": "Test kümesi örneklerinden oluşturuldu"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=2)
    ap.add_argument("--max-words", type=int, default=220, help="Demo için okunabilir uzunlukta metinler")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    texts = pick_texts(args.per_class, rng, args.max_words)
    images = pick_images(args.per_class, rng)
    items = texts + images
    pdf = make_pdf(texts, images)
    if pdf:
        items.append(pdf)
    (OUT / "manifest.json").write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(items)} örnek yazıldı: {OUT}")


if __name__ == "__main__":
    main()
