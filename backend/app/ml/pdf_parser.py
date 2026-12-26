"""
PDF ayrıştırma (FR-03, FR-04, FR-05, FR-24) — PyMuPDF.

Sınırlar (EK A.6.1): şifresiz, ≤5 MB, ≤5 sayfa, ≤5 desteklenen gömülü görsel,
toplam metin ≤2.500 token (özel tokenlar hariç). Sınır aşılırsa PDF bütünüyle
kontrollü olarak reddedilir. OCR ve metadata analizi kapsam dışıdır.

Desteklenen gömülü görsel: en kısa kenarı ≥64 piksel olan ve Pillow ile
çözülebilen görsel. Daha küçük olanlar (ikon, logo parçası) bileşen sayılmaz.
Bulunan ama çözülemeyen görsel 'basarisiz' bileşen olarak raporlanır.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

from PIL import Image

from ..config import settings
from ..errors import GirdiHatasi
from ..validation import validate_pdf_header


@dataclass
class PdfImageItem:
    page: int
    order: int
    image: Image.Image | None
    error: str | None = None


@dataclass
class ParsedPdf:
    page_count: int
    page_texts: list[tuple[int, str]]  # (sayfa_no, metin) — boş sayfalar dahil edilmez
    images: list[PdfImageItem]
    skipped_small_images: int = 0
    warnings: list[str] = field(default_factory=list)


def _open(data: bytes):
    try:
        import pymupdf as fitz  # PyMuPDF >= 1.24
    except ImportError:  # eski sürümler
        import fitz  # type: ignore
    try:
        return fitz.open(stream=data, filetype="pdf")
    except Exception:
        raise GirdiHatasi("PDF açılamadı; dosya bozuk olabilir.")


def parse_pdf(data: bytes, token_counter) -> ParsedPdf:
    validate_pdf_header(data)
    doc = _open(data)
    try:
        if doc.needs_pass:
            raise GirdiHatasi("Şifreli PDF dosyaları desteklenmez.")
        if doc.page_count == 0:
            raise GirdiHatasi("PDF hiç sayfa içermiyor.")
        if doc.page_count > settings.max_pdf_pages:
            raise GirdiHatasi(f"PDF en fazla {settings.max_pdf_pages} sayfa olabilir ({doc.page_count} sayfa gönderildi).")

        page_texts: list[tuple[int, str]] = []
        images: list[PdfImageItem] = []
        skipped_small = 0
        total_tokens = 0
        for pno in range(doc.page_count):
            page = doc.load_page(pno)
            page_no = pno + 1

            text = page.get_text("text") or ""
            text = "\n".join(line.rstrip() for line in text.splitlines()).strip()
            if text:
                page_texts.append((page_no, text))
                total_tokens += token_counter.count_tokens(text, special=False)

            seen: set[int] = set()
            order = 0
            for info in page.get_images(full=True):
                xref = info[0]
                if xref in seen:
                    continue
                seen.add(xref)
                try:
                    raw = doc.extract_image(xref)
                except Exception:
                    raw = None
                if not raw or not raw.get("image"):
                    order += 1
                    images.append(PdfImageItem(page_no, order, None, "Gömülü görsel çıkarılamadı."))
                    continue
                if min(raw.get("width", 0), raw.get("height", 0)) < settings.min_pdf_image_side:
                    skipped_small += 1
                    continue
                order += 1
                try:
                    img = Image.open(io.BytesIO(raw["image"]))
                    img.load()
                    images.append(PdfImageItem(page_no, order, img.convert("RGB")))
                except Exception:
                    images.append(
                        PdfImageItem(page_no, order, None, f"Görsel kodlaması desteklenmiyor ({raw.get('ext', '?')}).")
                    )

        if len(images) > settings.max_pdf_images:
            raise GirdiHatasi(f"PDF en fazla {settings.max_pdf_images} gömülü görsel içerebilir ({len(images)} bulundu).")
        if total_tokens > settings.max_pdf_text_tokens:
            raise GirdiHatasi(
                f"PDF metni en fazla {settings.max_pdf_text_tokens} token olabilir ({total_tokens} token bulundu)."
            )

        warnings = []
        if skipped_small:
            warnings.append(f"{skipped_small} küçük görsel (<{settings.min_pdf_image_side} px) analiz dışı bırakıldı.")
        if not page_texts and not images:
            warnings.append("PDF'te çıkarılabilir metin veya görsel bulunamadı (taranmış belge olabilir; OCR kapsam dışıdır).")
        return ParsedPdf(doc.page_count, page_texts, images, skipped_small, warnings)
    finally:
        doc.close()
