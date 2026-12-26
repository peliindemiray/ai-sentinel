"""
Servis katmanı hataları. API katmanı bunları uygun HTTP durum kodlarına çevirir
(main.py içindeki exception handler). Mesajlar doğrudan kullanıcıya gösterilir (FR-20).
"""


class SentinelError(Exception):
    status_code = 400

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class GirdiHatasi(SentinelError):
    """Geçersiz girdi: boş metin, Türkçe olmayan metin, bozuk/desteklenmeyen dosya..."""
    status_code = 422


class DosyaCokBuyuk(GirdiHatasi):
    status_code = 413


class YetkisizErisim(SentinelError):
    """Giriş yapılmamış (misafir) kullanıcı üye işlevine erişmeye çalıştı (FR-21)."""
    status_code = 401


class BulunamadiHatasi(SentinelError):
    """Kayıt yok ya da başka kullanıcıya ait (bilgi sızdırmamak için ikisi de 404)."""
    status_code = 404


class CakismaHatasi(SentinelError):
    status_code = 409


class CokFazlaDeneme(SentinelError):
    status_code = 429


class ModelHazirDegil(SentinelError):
    """Model dosyası bulunamadı / yüklenemedi."""
    status_code = 503


class ModelHatasi(SentinelError):
    """Model çalışırken beklenmeyen hata."""
    status_code = 500
