"""
PDF analiz raporu (FR-10) — reportlab.

24 saat içinde: sınıf, skorlar, metin vurguları ve Grad-CAM görselleri.
24 saat sonra: yalnız içeriksiz özet (NFR-12); ham içerik ve harita yer almaz.
Türkçe karakterler için DejaVuSans yazı tipi gömülür.
"""
from __future__ import annotations

import base64
import io
from datetime import datetime, timedelta, timezone
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"
_FONTS_READY = False

OLIVE = colors.HexColor("#3F5A2E")
SAND = colors.HexColor("#F4EEDF")
CLASS_TR = {"Human": "İnsan", "AI-Generated": "Yapay zekâ", "Hybrid": "Hibrit", "Real": "Gerçek"}
TYPE_TR = {"metin": "Metin", "gorsel": "Görsel", "pdf": "PDF"}
STATUS_TR = {"basarili": "Başarılı", "kismi": "Kısmi", "basarisiz": "Başarısız"}


def _fonts():
    global _FONTS_READY
    if not _FONTS_READY:
        pdfmetrics.registerFont(TTFont("DejaVu", str(FONT_DIR / "DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
        _FONTS_READY = True


def _local_time(iso_str: str) -> str:
    dt = datetime.strptime(iso_str, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc)
    try:
        from zoneinfo import ZoneInfo

        return dt.astimezone(ZoneInfo("Europe/Istanbul")).strftime("%d.%m.%Y %H:%M")
    except Exception:  # Windows'ta tzdata paketi yoksa
        return (dt + timedelta(hours=3)).strftime("%d.%m.%Y %H:%M") + " (UTC+3)"


def _img_from_data_url(data_url: str, max_w: float, max_h: float) -> RLImage:
    raw = base64.b64decode(data_url.split(",", 1)[1])
    reader = ImageReader(io.BytesIO(raw))
    w, h = reader.getSize()
    scale = min(max_w / w, max_h / h, 1.0)
    return RLImage(io.BytesIO(raw), width=w * scale, height=h * scale)


# Vurgu renk skalası — arayüzdeki (frontend/src/format.js HL_LEVELS) ile aynı dört düzey.
# Skor: sözcüğün karara katkısı, metindeki en etkili sözcük = 1 olacak şekilde ölçeklenmiş.
HL_LEVELS = [(0.12, 0.25, 0.18), (0.25, 0.50, 0.35), (0.50, 0.75, 0.55), (0.75, 1.01, 0.78)]
HL_RGB = {"Human": (63, 122, 74), "Real": (63, 122, 74), "AI-Generated": (196, 86, 58), "Hybrid": (201, 141, 32)}


def _level_hex(rgb: tuple[int, int, int], alpha: float) -> str:
    """Rengi beyaz zemin üzerinde verilen saydamlıkla karıştırır (PDF'te saydamlık yerine düz renk)."""
    return "#" + "".join(f"{round(255 - alpha * (255 - c)):02X}" for c in rgb)


def _level_of(w: float) -> int | None:
    for i, (lo, hi, _) in enumerate(HL_LEVELS):
        if lo <= w < hi:
            return i
    return None


def _highlighted(text: str, vurgular: list[dict], rgb: tuple[int, int, int]) -> str:
    """Vurgulu sözcükleri katkı düzeyine göre koyulaşan arka plan rengiyle işaretler (reportlab Paragraph)."""
    shades = [_level_hex(rgb, a) for _, _, a in HL_LEVELS]
    parts, pos = [], 0
    for v in sorted(vurgular, key=lambda v: v["baslangic"]):
        s, e, w = v["baslangic"], v["bitis"], v["skor"]
        lvl = _level_of(w)
        if s < pos or lvl is None:
            continue
        parts.append(escape(text[pos:s]))
        parts.append(f'<font backColor="{shades[lvl]}">{escape(text[s:e])}</font>')
        pos = e
    parts.append(escape(text[pos:]))
    return "".join(parts).replace("\n", "<br/>")


def _legend(rgb: tuple[int, int, int], style: ParagraphStyle) -> Table:
    labels = ["%12–25", "%25–50", "%50–75", "%75–100"]
    ink = ParagraphStyle("legend", parent=style, textColor=colors.black)
    cells = [[Paragraph("Katkı:", style)] + [Paragraph(lb, ink) for lb in labels]]
    t = Table(cells, colWidths=[14 * mm] + [20 * mm] * 4, hAlign="LEFT")
    st = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (1, 0), (-1, -1), "CENTER")]
    for i, (_, _, a) in enumerate(HL_LEVELS, start=1):
        st.append(("BACKGROUND", (i, 0), (i, 0), colors.HexColor(_level_hex(rgb, a))))
    t.setStyle(TableStyle(st))
    return t


def build_report(analysis: dict) -> bytes:
    _fonts()
    body = ParagraphStyle("body", fontName="DejaVu", fontSize=9.5, leading=13)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10.5, textColor=colors.HexColor("#555555"))
    h1 = ParagraphStyle("h1", fontName="DejaVu-Bold", fontSize=17, leading=21, textColor=OLIVE, spaceAfter=4)
    h2 = ParagraphStyle("h2", fontName="DejaVu-Bold", fontSize=11.5, leading=15, textColor=OLIVE, spaceBefore=8, spaceAfter=3)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                            title=f"AI Sentinel Analiz Raporu #{analysis.get('analiz_id')}")
    story = [Paragraph("AI Sentinel — Analiz Raporu", h1)]

    meta = [
        ["Analiz no", str(analysis.get("analiz_id") or "-")],
        ["Tür", TYPE_TR.get(analysis["tur"], analysis["tur"])],
        ["Tarih", _local_time(analysis["tarih"])],
        ["Durum", STATUS_TR.get(analysis["durum"], analysis["durum"])],
        ["Bileşen sayısı", str(len(analysis["bilesenler"]))],
    ]
    t = Table(meta, colWidths=[38 * mm, 120 * mm])
    t.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "DejaVu", 9.5), ("FONT", (0, 0), (0, -1), "DejaVu-Bold", 9.5),
                           ("BACKGROUND", (0, 0), (0, -1), SAND), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#D9D2BF")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story += [t, Spacer(1, 4)]
    story.append(Paragraph(
        "Skorlar modelin sınıf olasılık tahminidir; içeriğin kesin kökenini kanıtlamaz ve tek başına "
        "akademik/hukuki karar için kullanılmamalıdır. Metinde \"Yapay zekâ\" olasılığı, metnin tamamında veya bir kısmında "
        "yapay zekâ katkısı olduğuna dair modelin güvenidir; metnin yüzde kaçının yapay zekâ ile yazıldığını göstermez.",
        small))
    if analysis.get("icerik_silindi"):
        story.append(Spacer(1, 4))
        story.append(Paragraph("<b>Not:</b> 24 saatlik saklama süresi dolduğu için ham içerik ve ayrıntılı açıklamalar "
                               "silinmiştir; bu rapor yalnız özet sonuçları içerir.", body))

    for comp in analysis["bilesenler"]:
        title = f"Bileşen {comp['sira']} — {TYPE_TR[comp['tur']]}"
        if comp.get("sayfa_no"):
            title += f" (sayfa {comp['sayfa_no']})"
        story.append(Paragraph(title, h2))
        if comp["durum"] != "basarili" or not comp.get("sonuc"):
            story.append(Paragraph(f"Durum: Başarısız — {escape(comp.get('hata') or 'bilinmeyen hata')}", body))
            continue
        res = comp["sonuc"]
        skorlar, sinif = res["skorlar"], res["sinif"]
        if comp["tur"] == "metin" and "Hybrid" in skorlar:  # eski (3 sınıflı) kayıtlar: iki sınıfa indir
            p_h = skorlar.get("Human", 0.0)
            skorlar = {"Human": p_h, "AI-Generated": sum(v for k, v in skorlar.items() if k != "Human")}
            sinif = "AI-Generated" if skorlar["AI-Generated"] > p_h else "Human"

        def _name(k):
            if comp["tur"] == "metin" and k == "AI-Generated":
                return "Yapay zekâ (tamamen veya kısmen)"
            return f"{CLASS_TR.get(k, k)} ({k})"

        rows = [["Sınıf", "Olasılık"]] + [
            [_name(k) + ("  ← tahmin" if k == sinif else ""), f"{v * 100:.1f} %"]
            for k, v in skorlar.items()
        ]
        st = Table(rows, colWidths=[90 * mm, 30 * mm])
        st.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "DejaVu", 9), ("FONT", (0, 0), (-1, 0), "DejaVu-Bold", 9),
                                ("BACKGROUND", (0, 0), (-1, 0), SAND), ("ALIGN", (1, 0), (1, -1), "RIGHT"),
                                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#D9D2BF"))]))
        story += [st, Spacer(1, 3)]
        story.append(Paragraph(f"Model: {escape(res['model']['ad'])} ({escape(res['model']['surum'])}) · "
                               f"Açıklama yöntemi: {escape(res['aciklama_ozeti'])}", small))
        ac = res.get("aciklama")
        icerik = comp.get("icerik") or {}
        if comp["tur"] == "metin" and ac and icerik.get("metin"):
            rgb = HL_RGB.get(sinif, HL_RGB["AI-Generated"])
            karar = "İnsan yazımı" if sinif == "Human" else "Yapay zekâ"
            story.append(Spacer(1, 3))
            story.append(Paragraph(
                f"Vurgulanan sözcükler modelin \"{karar}\" kararını destekleyen sözcüklerdir. Katkı Integrated Gradients "
                "ile ölçülür: her sözcük boş bir referanstan ([MASK]) gerçek hâline adım adım getirilirken karar skoruna "
                "yaptığı toplam etki hesaplanır. Renk koyulaştıkça katkı büyür; en etkili sözcük %100 kabul edilir. "
                "Katkısı %12'nin altında kalan ya da karara ters yönde etki eden sözcükler işaretlenmez.", small))
            story.append(Spacer(1, 2))
            story.append(_legend(rgb, small))
            story.append(Spacer(1, 3))
            story.append(Paragraph(_highlighted(icerik["metin"], ac.get("vurgular", []), rgb), body))
        if comp["tur"] == "gorsel" and ac and icerik.get("onizleme") and ac.get("isi_haritasi"):
            story.append(Spacer(1, 3))
            imgs = Table([[_img_from_data_url(icerik["onizleme"], 78 * mm, 70 * mm),
                           _img_from_data_url(ac["isi_haritasi"], 78 * mm, 70 * mm)],
                          [Paragraph("Özgün görsel", small), Paragraph("Grad-CAM ısı haritası", small)]])
            story.append(imgs)
            if ac.get("uyari"):
                story.append(Paragraph(escape(ac["uyari"]), small))

    for w in analysis.get("uyarilar", []):
        story.append(Spacer(1, 4))
        story.append(Paragraph(escape(w), small))

    doc.build(story)
    return buf.getvalue()
