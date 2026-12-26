"""
Sunucu tarafı girdi doğrulama (FR-01, FR-02, FR-19, FR-20).

Kural: geçersiz girdi asla modele gitmez. Dosya türü, istemcinin gönderdiği
Content-Type'a veya uzantıya göre değil, dosyanın ilk baytlarına (magic number)
ve gerçekten açılabilir olmasına göre belirlenir.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image, UnidentifiedImageError

from .config import settings
from .errors import DosyaCokBuyuk, GirdiHatasi

JPEG_MAGIC = b"\xff\xd8\xff"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
PDF_MAGIC = b"%PDF-"


@dataclass
class ValidText:
    text: str
    tokens: int
    lang: str
    tr_conf: float


def validate_text(text: str | None, token_counter, lang_checker) -> ValidText:
    text = (text or "").strip()
    if not text:
        raise GirdiHatasi("Metin boş olamaz.")
    n_tokens = token_counter.count_tokens(text, special=True)
    if n_tokens > settings.max_text_tokens:
        raise GirdiHatasi(
            f"Metin en fazla {settings.max_text_tokens} token olabilir; girilen metin {n_tokens} token. "
            "Uzun belgeler için PDF analizini kullanabilirsiniz."
        )
    ok, top, conf = lang_checker.is_turkish(text, settings.min_tr_confidence)
    if not ok:
        raise GirdiHatasi(
            "Metin Türkçe olarak doğrulanamadı "
            f"(algılanan dil: {top or 'belirsiz'}, Türkçe güveni: {conf:.2f}; gereken ≥ {settings.min_tr_confidence:.2f})."
        )
    return ValidText(text=text, tokens=n_tokens, lang=top, tr_conf=conf)


def check_size(data: bytes, limit: int, kind: str) -> None:
    if not data:
        raise GirdiHatasi(f"{kind} dosyası boş.")
    if len(data) > limit:
        raise DosyaCokBuyuk(f"{kind} dosyası en fazla {limit / 1_000_000:.0f} MB olabilir ({len(data) / 1_000_000:.1f} MB gönderildi).")


def sniff_image_format(data: bytes) -> str | None:
    if data.startswith(JPEG_MAGIC):
        return "JPEG"
    if data.startswith(PNG_MAGIC):
        return "PNG"
    return None


def open_image_strict(data: bytes) -> Image.Image:
    """Baytları gerçekten çözülebilir bir RGB görsele dönüştürür; olmazsa GirdiHatasi."""
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()  # yapısal bütünlük
        img = Image.open(io.BytesIO(data))
        img.load()  # piksel verisini gerçekten çöz (kesik dosyaları yakalar)
    except Image.DecompressionBombError:
        raise GirdiHatasi("Görsel çözünürlüğü çok yüksek; işlenemez.")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise GirdiHatasi("Görsel dosyası bozuk veya açılamıyor.")
    if img.width < 16 or img.height < 16:
        raise GirdiHatasi("Görsel çok küçük (en az 16×16 piksel olmalı).")
    return img.convert("RGB")


def validate_image(data: bytes) -> Image.Image:
    check_size(data, settings.max_image_bytes, "Görsel")
    fmt = sniff_image_format(data)
    if fmt is None:
        raise GirdiHatasi("Yalnızca JPEG ve PNG görseller desteklenir (dosya içeriği bu biçimlerde değil).")
    return open_image_strict(data)


def validate_pdf_header(data: bytes) -> None:
    check_size(data, settings.max_pdf_bytes, "PDF")
    if not data.lstrip()[:5] == PDF_MAGIC:
        raise GirdiHatasi("Dosya geçerli bir PDF değil.")
