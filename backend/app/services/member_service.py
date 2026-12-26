"""Üyeye özgü işlevler: geçmiş, favoriler, karşılaştırma, hesap (FR-08, FR-09, FR-15, FR-16, FR-18, FR-23)."""
from __future__ import annotations

from ..database import get_conn, iso, utcnow
from ..errors import BulunamadiHatasi, GirdiHatasi
from .analysis_store import list_analyses, load_analysis

VALID_TYPES = {None, "metin", "gorsel", "pdf"}


def _check_type(tur: str | None) -> str | None:
    tur = tur or None
    if tur not in VALID_TYPES:
        raise GirdiHatasi("Tür filtresi metin, gorsel veya pdf olmalıdır.")
    return tur


def history(user_id: int, tur: str | None, baslangic: str | None, bitis: str | None) -> list[dict]:
    tur = _check_type(tur)
    if baslangic and bitis and baslangic > bitis:
        raise GirdiHatasi("Başlangıç tarihi bitiş tarihinden sonra olamaz.")
    with get_conn() as conn:
        return list_analyses(conn, user_id, tur, baslangic, bitis)


def detail(user_id: int, analiz_id: int) -> dict:
    with get_conn() as conn:
        a = load_analysis(conn, user_id, analiz_id)
    if a is None:
        raise BulunamadiHatasi("Analiz bulunamadı.")
    return a


def delete(user_id: int, analiz_id: int) -> None:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM analiz WHERE analiz_id = ? AND kullanici_id = ?", (analiz_id, user_id))
        if cur.rowcount == 0:
            raise BulunamadiHatasi("Analiz bulunamadı.")


def add_favorite(user_id: int, analiz_id: int) -> None:
    with get_conn() as conn:
        owner = conn.execute("SELECT kullanici_id FROM analiz WHERE analiz_id = ?", (analiz_id,)).fetchone()
        if owner is None or owner["kullanici_id"] != user_id:
            raise BulunamadiHatasi("Analiz bulunamadı.")
        # Tekrar ekleme mükerrer kayıt yaratmaz (FR-15): birincil anahtar + OR IGNORE
        conn.execute(
            "INSERT OR IGNORE INTO favori (kullanici_id, analiz_id, eklenme_tarihi) VALUES (?, ?, ?)",
            (user_id, analiz_id, iso(utcnow())),
        )


def remove_favorite(user_id: int, analiz_id: int) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM favori WHERE kullanici_id = ? AND analiz_id = ?", (user_id, analiz_id))


def favorites(user_id: int, tur: str | None) -> list[dict]:
    tur = _check_type(tur)
    with get_conn() as conn:
        return list_analyses(conn, user_id, tur, only_favorites=True)


def compare(user_id: int, a_id: int, b_id: int) -> dict:
    if a_id == b_id:
        raise GirdiHatasi("Karşılaştırma için iki farklı analiz seçin.")
    with get_conn() as conn:
        a = load_analysis(conn, user_id, a_id)
        b = load_analysis(conn, user_id, b_id)
    if a is None or b is None:  # yabancı kayıt reddedilir (FR-09)
        raise BulunamadiHatasi("Analizlerden biri bulunamadı.")
    if a["tur"] != b["tur"]:
        raise GirdiHatasi("Yalnızca aynı türdeki iki analiz karşılaştırılabilir.")
    return {"tur": a["tur"], "a": a, "b": b}


def account(user: dict) -> dict:
    with get_conn() as conn:
        n = conn.execute("SELECT COUNT(*) AS n FROM analiz WHERE kullanici_id = ?", (user["kullanici_id"],)).fetchone()["n"]
        f = conn.execute("SELECT COUNT(*) AS n FROM favori WHERE kullanici_id = ?", (user["kullanici_id"],)).fetchone()["n"]
    return {"e_posta": user["e_posta"], "olusturma_tarihi": user.get("olusturma_tarihi"), "analiz_sayisi": n, "favori_sayisi": f}
