"""
Süreli saklama (NFR-12).

- Analizden 24 saat sonra: ham metin, görsel önizlemesi, token konumları ve
  ısı haritası silinir; yalnız içeriksiz özet kalır (tür, tarih, model sürümü,
  bileşen durumu, sınıf/skor, yöntem bilgisi).
- Analizden 180 gün sonra: özet de silinir (bileşen, sonuç ve favoriler CASCADE ile).
- Süresi dolan oturumlar silinir.
Uygulama açılışında ve her 10 dakikada bir çalışır (main.py).
"""
from __future__ import annotations

from ..database import get_conn, iso, utcnow


def run_retention(now_iso: str | None = None) -> dict:
    now_iso = now_iso or iso(utcnow())
    with get_conn() as conn:
        due = [r["analiz_id"] for r in conn.execute(
            "SELECT analiz_id FROM analiz WHERE icerik_silindi = 0 AND icerik_silinme_tarihi <= ?", (now_iso,)
        )]
        for aid in due:
            conn.execute("UPDATE bilesen SET icerik = NULL WHERE analiz_id = ?", (aid,))
            conn.execute(
                "UPDATE sonuc SET aciklama_detay = NULL WHERE bilesen_id IN (SELECT bilesen_id FROM bilesen WHERE analiz_id = ?)",
                (aid,),
            )
            conn.execute("UPDATE analiz SET icerik_silindi = 1 WHERE analiz_id = ?", (aid,))
        deleted = conn.execute("DELETE FROM analiz WHERE silinme_tarihi <= ?", (now_iso,)).rowcount
        sessions = conn.execute("DELETE FROM oturum WHERE son_gecerlilik <= ?", (now_iso,)).rowcount
    return {"icerigi_silinen_analiz": len(due), "silinen_analiz": deleted, "silinen_oturum": sessions}
