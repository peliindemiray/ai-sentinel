"""
Analiz akışı: doğrula -> modele yönlendir -> açıklama üret -> (üyeyse) kaydet.

Mimari (Şekil 1.1): metin ve görsel doğrudan ilgili modele, PDF önce
ayrıştırıcıya gider; PDF'ten çıkan her metin parçası ve görsel ayrı bir
bileşen olarak analiz edilir ve belge altında ayrı ayrı sunulur (FR-31–33).
"""
from __future__ import annotations

import logging

from ..config import settings
from ..database import get_conn
from ..errors import GirdiHatasi, ModelHatasi
from ..ml.imaging import to_data_url
from ..ml.labels import scores_dict, text_binary
from ..ml.pdf_parser import parse_pdf
from ..validation import validate_image, validate_text
from .analysis_store import build_summary, now_iso, overall_status, save_analysis

log = logging.getLogger("ai_sentinel.analysis")

MIN_PDF_CHUNK_WORDS = 5


# ---------------------------------------------------------------- bileşen üreticiler
def _failed(tur: str, sira: int, sayfa_no: int | None, hata: str, icerik: dict | None = None) -> dict:
    return {"bilesen_id": None, "sayfa_no": sayfa_no, "sira": sira, "tur": tur, "durum": "basarisiz",
            "hata": hata, "icerik": icerik, "sonuc": None}


def _text_component(reg, text: str, sira: int, sayfa_no: int | None = None) -> dict:
    model = reg.require_text()
    with reg.lock:
        probs, _ = model.predict(text)
        # Gösterim iki sınıflı: İnsan / Yapay zekâ (= AI-Generated + Hybrid). Açıklama da bu kararı açıklar.
        cls, skorlar = text_binary(probs, model.classes)
        aciklama = dict(model.explain(text, cls))
        aciklama["uc_sinif_skorlari"] = scores_dict(probs, model.classes)  # şeffaflık için modelin ham çıktısı
    return {
        "bilesen_id": None,
        "sayfa_no": sayfa_no,
        "sira": sira,
        "tur": "metin",
        "durum": "basarili",
        "hata": None,
        "icerik": {"metin": text},
        "sonuc": {
            "sinif": cls,
            "skorlar": skorlar,
            "model": {"ad": model.name, "surum": model.version},
            "aciklama_ozeti": model.summary(),
            "aciklama": aciklama,
        },
    }


def _image_component(reg, img, sira: int, sayfa_no: int | None = None) -> dict:
    model = reg.require_image()
    with reg.lock:
        out = model.analyze(img)
    return {
        "bilesen_id": None,
        "sayfa_no": sayfa_no,
        "sira": sira,
        "tur": "gorsel",
        "durum": "basarili",
        "hata": None,
        "icerik": {"onizleme": to_data_url(img)},
        "sonuc": {
            "sinif": model.classes[out["target"]],
            "skorlar": scores_dict(out["probs"], model.classes),
            "model": {"ad": model.name, "surum": model.version},
            "aciklama_ozeti": model.summary(),
            "aciklama": out["aciklama"],
        },
    }


def _assemble(tur: str, components: list[dict], warnings: list[str] | None = None) -> dict:
    analysis = {
        "analiz_id": None,
        "tur": tur,
        "durum": overall_status(components),
        "tarih": now_iso(),
        "icerik_silindi": False,
        "icerik_silinme_tarihi": None,
        "favori": False,
        "uyarilar": warnings or [],
        "bilesenler": components,
    }
    analysis["ozet"] = build_summary(analysis)
    return analysis


def _persist_if_member(analysis: dict, user_id: int | None) -> dict:
    # FR-07: üyenin başarılı ve kısmi sonuçları saklanır. Misafir sonucu hiç yazılmaz (NFR-12).
    if user_id is not None and analysis["durum"] in ("basarili", "kismi"):
        with get_conn() as conn:
            save_analysis(conn, user_id, analysis)
    return analysis


# ---------------------------------------------------------------- dış arayüz
def analyze_text(reg, text: str | None, user_id: int | None) -> dict:
    reg.require_text()  # model yoksa doğrulamaya girmeden 503
    valid = validate_text(text, reg.token_counter, reg.lang)
    try:
        comp = _text_component(reg, valid.text, sira=1)
    except Exception as exc:
        log.exception("Metin analizi başarısız")
        raise ModelHatasi("Metin analizi sırasında model hatası oluştu. Lütfen tekrar deneyin.") from exc
    return _persist_if_member(_assemble("metin", [comp]), user_id)


def analyze_image(reg, data: bytes, user_id: int | None) -> dict:
    reg.require_image()
    img = validate_image(data)
    try:
        comp = _image_component(reg, img, sira=1)
    except Exception as exc:
        log.exception("Görsel analizi başarısız")
        raise ModelHatasi("Görsel analizi sırasında model hatası oluştu. Lütfen tekrar deneyin.") from exc
    return _persist_if_member(_assemble("gorsel", [comp]), user_id)


def analyze_pdf(reg, data: bytes, user_id: int | None) -> dict:
    if reg.text is None and reg.image is None:
        reg.require_text()  # ikisi de yoksa 503
    parsed = parse_pdf(data, reg.token_counter)
    components: list[dict] = []
    sira = 0

    # 1) Metin: her sayfa <=512 tokenlık örtüşmesiz parçalara bölünür (FR-31)
    for page_no, page_text in parsed.page_texts:
        for start, end in reg.token_counter.split_chunks(page_text, settings.max_text_tokens):
            chunk = page_text[start:end].strip()
            if not chunk:
                continue
            sira += 1
            if len(chunk.split()) < MIN_PDF_CHUNK_WORDS:
                components.append(_failed("metin", sira, page_no, f"Metin parçası çok kısa (<{MIN_PDF_CHUNK_WORDS} sözcük).", {"metin": chunk}))
                continue
            ok, top, conf = reg.lang.is_turkish(chunk, settings.min_tr_confidence)
            if not ok:
                components.append(_failed("metin", sira, page_no, f"Türkçe olarak doğrulanamadı (algılanan: {top or 'belirsiz'}, güven {conf:.2f}).", {"metin": chunk}))
                continue
            if reg.text is None:
                components.append(_failed("metin", sira, page_no, "Metin modeli yüklü değil.", {"metin": chunk}))
                continue
            try:
                components.append(_text_component(reg, chunk, sira, page_no))
            except Exception:
                log.exception("PDF metin parçası analiz edilemedi")
                components.append(_failed("metin", sira, page_no, "Model hatası.", {"metin": chunk}))

    # 2) Gömülü görseller görsel modeline aktarılır (FR-32)
    for item in parsed.images:
        sira += 1
        if item.image is None:
            components.append(_failed("gorsel", sira, item.page, item.error or "Görsel çıkarılamadı."))
            continue
        preview = {"onizleme": to_data_url(item.image)}
        if reg.image is None:
            components.append(_failed("gorsel", sira, item.page, "Görsel modeli yüklü değil.", preview))
            continue
        try:
            components.append(_image_component(reg, item.image, sira, item.page))
        except Exception:
            log.exception("PDF görseli analiz edilemedi")
            components.append(_failed("gorsel", sira, item.page, "Model hatası.", preview))

    warnings = list(parsed.warnings)
    warnings.insert(0, f"Belge {parsed.page_count} sayfa. Bileşen sonuçları ayrı sunulur; tek bir belge skoru üretilmez.")
    analysis = _assemble("pdf", components, warnings)
    analysis["ozet"]["sayfa"] = parsed.page_count
    return _persist_if_member(analysis, user_id)


def ensure_member(user) -> int:
    from ..errors import YetkisizErisim

    if user is None:
        raise YetkisizErisim("Bu işlev için giriş yapmalısınız.")
    return int(user["kullanici_id"])


__all__ = ["analyze_text", "analyze_image", "analyze_pdf", "ensure_member", "GirdiHatasi"]
