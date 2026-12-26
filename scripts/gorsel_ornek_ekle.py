"""
Görsel örneklerini demo "Örnek analizler" listesine ekler (Pelin'in bilgisayarında, sunucu kapalıyken).

Girdi:  training/data/gorsel_ornekleri/
            gercek/*.jpg|png     gerçek fotoğraflar
            yapay/*.jpg|png      yapay zekâ ile üretilmiş görseller
            bilgi.csv            (isteğe bağlı) dosya, etiket, uretici, mimari, kaynak
                                 Beren'in gorsel_ornek_hazirla.py çıktısı; yoksa üretici "belirtilmemiş" yazılır.

Her görsel sitedeki görsel modelinden (backend/models/image) aynen sitedeki gibi geçirilir:
  * Tüm tahminler reports/gorsel_ornek/tahminler.csv dosyasına yazılır (doğru/yanlış hepsi).
  * Her sınıftan --adet kadar DOĞRU tahmin edilen görsel, farklı üreticiler öncelikli seçilir.
  * Seçilenler backend/samples/ klasörüne kopyalanır ve manifest.json'a eklenir.
    Eski görsel örnekleri silinir; metin örneklerine dokunulmaz.
  * Demo PDF'i (ornek-belge.pdf) metin + görsel içerecek şekilde yeniden oluşturulur:
    S1 = insan metni + gerçek fotoğraf, S2 = yapay zekâ metni + yapay zekâ görseli.
    PDF sitedeki ayrıştırıcıyla açılıp içinden çıkan görseller modelden geçirilerek kontrol edilir.

Not: Demo örnekleri modelin doğru bildiği görsellerden seçilir. Başarı oranı için Beren'in test
sonuçları (backend/models/image/convnext_tiny/metrics.json) kullanılmalıdır.

İndirilenler klasöründe gorsel_ornekleri.zip (Beren'in gönderdiği) varsa önce oradan açılır; böylece
zip'i elle ayıklamak gerekmez ve dosyalar orijinal hâliyle kullanılır (--zip-yok ile kapatılır).

Kullanım:  gorsel_ornek_ekle.bat   veya   python scripts/gorsel_ornek_ekle.py [--adet 3] [--hepsi]
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import zipfile
from xml.sax.saxutils import escape
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import settings  # noqa: E402
from app.ml.registry import ModelRegistry, _pick_device  # noqa: E402
from app.ml.pdf_parser import parse_pdf  # noqa: E402
from app.validation import validate_image  # noqa: E402

FOLDERS = {"gercek": "Real", "yapay": "AI-Generated"}
EXTS = {".jpg", ".jpeg", ".png"}
TITLE = {"Real": "Gerçek fotoğraf", "AI-Generated": "Yapay zekâ görseli"}
SLUG = {"Real": "gercek", "AI-Generated": "yapay"}


def extract_zip(zip_path: Path, dest: Path) -> int:
    """Zip'teki gercek/, yapay/ ve bilgi.csv dosyalarını dest'e açar (Windows '\\' yolları dahil, klasör dışına çıkmadan)."""
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            parts = [x for x in info.filename.replace("\\", "/").split("/") if x and x not in (".", "..")]
            if not parts or info.filename.endswith(("/", "\\")):
                continue
            if parts[0] == "gorsel_ornekleri":
                parts = parts[1:]
            ok = (len(parts) == 1 and parts[0] == "bilgi.csv") or (
                len(parts) == 2 and parts[0] in FOLDERS and Path(parts[1]).suffix.lower() in EXTS)
            if not ok:
                continue
            target = dest.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(info))
            n += 1
    return n


def read_info(src: Path) -> dict[str, dict]:
    p = src / "bilgi.csv"
    if not p.is_file():
        return {}
    with p.open(encoding="utf-8-sig") as f:
        return {r["dosya"].replace("\\", "/"): r for r in csv.DictReader(f)}


def build_demo_pdf(samples: Path, texts: list[dict], images: list[dict], reg, model) -> dict | None:
    """İki sayfalık demo PDF: S1 insan metni + gerçek fotoğraf, S2 yapay zekâ metni + yapay zekâ görseli."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer

    human = next((t for t in texts if t.get("gercek_etiket") == "Human"), None)
    ai = next((t for t in texts if t.get("gercek_etiket") == "AI-Generated"), None)
    real = next((i for i in images if i["gercek_etiket"] == "Real"), None)
    fake = next((i for i in images if i["gercek_etiket"] == "AI-Generated"), None)
    if not (human and ai and real and fake):
        print("\n  PDF yeniden oluşturulmadı (metin ya da görsel örneği eksik); eski PDF korunuyor.")
        return None

    fonts = ROOT / "backend" / "app" / "assets" / "fonts"
    pdfmetrics.registerFont(TTFont("DejaVu", str(fonts / "DejaVuSans.ttf")))
    st = ParagraphStyle("b", fontName="DejaVu", fontSize=11, leading=15)
    h = ParagraphStyle("h", fontName="DejaVu", fontSize=15, leading=19, spaceAfter=8)
    story = [Paragraph("AI Sentinel — Demo Belgesi", h)]
    story.append(Paragraph(escape((samples / human["dosya"]).read_text(encoding="utf-8")), st))
    story += [Spacer(1, 6 * mm), Image(str(samples / real["dosya"]), width=80 * mm, height=80 * mm, kind="proportional")]
    story.append(PageBreak())
    story.append(Paragraph(escape((samples / ai["dosya"]).read_text(encoding="utf-8")), st))
    story += [Spacer(1, 6 * mm), Image(str(samples / fake["dosya"]), width=80 * mm, height=80 * mm, kind="proportional")]
    out = samples / "ornek-belge.pdf"
    SimpleDocTemplate(str(out), pagesize=A4).build(story)

    # Sitedeki ayrıştırıcıyla kontrol: sınırlar, sayfa metinleri ve gömülü görseller
    data = out.read_bytes()
    parsed = parse_pdf(data, reg.token_counter)
    print(f"\nDemo PDF'i: {out.name} · {len(data) / 1e6:.1f} MB · {parsed.page_count} sayfa · "
          f"{len(parsed.page_texts)} metin sayfası · {len(parsed.images)} görsel")
    expected = {1: "Real", 2: "AI-Generated"}
    for it in parsed.images:
        if it.image is None:
            print(f"  ! S{it.page} görsel çözülemedi: {it.error}")
            continue
        o = model.analyze(it.image)
        pred = model.classes[o["target"]]
        mark = "✓" if pred == expected.get(it.page) else "✗"
        print(f"  {mark} S{it.page} görsel -> {pred} ({max(map(float, o['probs'])):.3f})")
    return {"id": "pdf-karisik-1", "tur": "pdf", "dosya": out.name,
            "gercek_etiket": "S1: insan metni + gerçek fotoğraf · S2: yapay zekâ metni + yapay zekâ görseli",
            "baslik": "Karışık içerikli demo PDF'i (2 sayfa, metin + görsel)",
            "kaynak": "Test kümesi örneklerinden oluşturuldu"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", default=str(ROOT / "training" / "data" / "gorsel_ornekleri"))
    ap.add_argument("--adet", type=int, default=3, help="Her sınıftan kaç örnek eklensin")
    ap.add_argument("--hepsi", action="store_true", help="Yanlış tahmin edilenleri de ekle (önerilmez)")
    ap.add_argument("--pdf-yok", action="store_true", help="Demo PDF'ini yeniden oluşturma")
    ap.add_argument("--zip", default=None, help="Görsel zip'i (varsayılan: İndirilenler\\gorsel_ornekleri.zip)")
    ap.add_argument("--zip-yok", action="store_true", help="Zip'ten açma; klasördeki dosyaları kullan")
    args = ap.parse_args()

    src = Path(args.kaynak)
    zip_path = Path(args.zip) if args.zip else Path.home() / "Downloads" / "gorsel_ornekleri.zip"
    if not args.zip_yok and zip_path.is_file():
        n = extract_zip(zip_path, src)
        print(f"{zip_path} açıldı: {n} dosya -> {src}")
    files = [(p, FOLDERS[d]) for d in FOLDERS for p in sorted((src / d).glob("*")) if p.suffix.lower() in EXTS]
    if not files:
        raise SystemExit(f"Görsel bulunamadı. Klasör yapısı: {src}\\gercek\\ ve {src}\\yapay\\")
    info = read_info(src)

    reg = ModelRegistry(settings)
    reg.device = _pick_device(settings.device)
    reg.load_image()
    if reg.image is None:
        raise SystemExit(f"Görsel modeli yüklenemedi: {reg.image_error}")
    model = reg.image
    print(f"Model: {model.name} ({model.version}) · cihaz: {reg.device} · {len(files)} görsel\n")

    results = []
    for p, label in files:
        rel = f"{p.parent.name}/{p.name}"
        meta = info.get(rel, {})
        row = {"dosya": rel, "gercek": label, "uretici": meta.get("uretici", "") or "belirtilmemiş",
               "mimari": meta.get("mimari", ""), "kaynak": meta.get("kaynak", "") or "Ekip tarafından eklendi",
               "tahmin": "", "olasilik": "", "dogru": False, "hata": ""}
        try:
            img = validate_image(p.read_bytes())  # sitedeki yükleme kurallarının aynısı
            out = model.analyze(img)
            probs = dict(zip(model.classes, map(float, out["probs"])))
            row["tahmin"] = model.classes[out["target"]]
            row["olasilik"] = round(probs[label], 4)
            row["dogru"] = row["tahmin"] == label
        except Exception as exc:  # bozuk / çok büyük dosya vb.
            row["hata"] = str(exc)
        results.append((p, row))
        mark = "✓" if row["dogru"] else ("!" if row["hata"] else "✗")
        detail = row["hata"] or f"tahmin {row['tahmin']:<13} P(gerçek sınıf)={row['olasilik']:.3f}"
        print(f"  {mark} {label:<13} {row['uretici'][:28]:<28} {detail}")

    rep = ROOT / "reports" / "gorsel_ornek"
    rep.mkdir(parents=True, exist_ok=True)
    with (rep / "tahminler.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0][1].keys()))
        w.writeheader()
        w.writerows(r for _, r in results)
    ok = sum(r["dogru"] for _, r in results)
    print(f"\nDoğru tahmin: {ok}/{len(results)}  (ayrıntı: {rep / 'tahminler.csv'})")

    # Seçim: her sınıftan, önce farklı üreticiler, sonra yüksek olasılık
    chosen = []
    for label in ("Real", "AI-Generated"):
        cands = [(p, r) for p, r in results if r["gercek"] == label and not r["hata"] and (r["dogru"] or args.hepsi)]
        cands.sort(key=lambda x: -float(x[1]["olasilik"] or 0))
        seen, first, rest = set(), [], []
        for c in cands:
            (rest if c[1]["uretici"] in seen else first).append(c)
            seen.add(c[1]["uretici"])
        picked = (first + rest)[: args.adet]
        if len(picked) < args.adet:
            print(f"  Uyarı: {TITLE[label]} için yalnız {len(picked)} uygun görsel var (istenen {args.adet}).")
        chosen += [(label, p, r) for p, r in picked]

    samples = settings.samples_dir
    samples.mkdir(parents=True, exist_ok=True)
    man_path = samples / "manifest.json"
    old = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else []
    for x in old:  # eski görsel örneklerinin dosyaları silinir
        if x.get("tur") == "gorsel" and x.get("dosya"):
            (samples / x["dosya"]).unlink(missing_ok=True)
    texts = [x for x in old if x.get("tur") == "metin"]
    others = [x for x in old if x.get("tur") not in ("metin", "gorsel")]

    items, counter = [], defaultdict(int)
    for label, p, r in chosen:
        counter[label] += 1
        sid = f"gorsel-{SLUG[label]}-{counter[label]}"
        ext = ".jpg" if p.suffix.lower() in (".jpg", ".jpeg") else ".png"
        shutil.copy2(p, samples / f"{sid}{ext}")
        uretici = r["uretici"] if r["uretici"] != "belirtilmemiş" else ""
        items.append({"id": sid, "tur": "gorsel", "dosya": f"{sid}{ext}", "gercek_etiket": label,
                      "baslik": f"{TITLE[label]} #{counter[label]}" + (f" ({uretici})" if uretici else ""),
                      "kaynak": r["kaynak"], "uretici": r["uretici"]})
    if not args.pdf_yok:
        pdf_item = build_demo_pdf(samples, texts, items, reg, model)
        if pdf_item:
            others = [x for x in others if x.get("id") != pdf_item["id"]] + [pdf_item]
    man_path.write_text(json.dumps(texts + items + others, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{len(items)} görsel örneği eklendi -> {samples}")
    for it in items:
        print(f"  {it['id']:<16} {it['baslik']}")
    print("\nSunucuyu yeniden başlatın; örnekler Hakkında > Örnek analizler bölümünde görünür.")


if __name__ == "__main__":
    main()
