"""
Analiz sonuçlarının veritabanına yazılması ve okunması (FR-07, FR-08).

Sonuç sözlüğünün yapısı (API'nin döndürdüğü biçim):
{
  "analiz_id", "tur", "durum", "tarih", "icerik_silindi", "icerik_silinme_tarihi", "favori",
  "ozet": {...},
  "uyarilar": [...],
  "bilesenler": [
     {"bilesen_id", "sayfa_no", "sira", "tur", "durum", "hata",
      "icerik": {"metin": ...} | {"onizleme": dataURL} | None,
      "sonuc": {"sinif", "skorlar", "model": {"ad","surum"}, "aciklama_ozeti", "aciklama": {...} | None} | None}
  ]
}
"""
from __future__ import annotations

import json
import sqlite3
from collections import Counter
from datetime import timedelta

from ..config import settings
from ..database import get_or_create_model_id, iso, parse_iso, utcnow


def build_summary(analysis: dict) -> dict:
    """Liste ekranları için içeriksiz özet. PDF için tek belge skoru üretilmez (FR-33)."""
    comps = analysis["bilesenler"]
    if analysis["tur"] in ("metin", "gorsel"):
        c = comps[0] if comps else None
        if c and c.get("sonuc"):
            return {"sinif": c["sonuc"]["sinif"], "skorlar": c["sonuc"]["skorlar"], "model": c["sonuc"]["model"]}
        return {}
    ok = [c for c in comps if c["durum"] == "basarili"]
    return {
        "metin_parca": sum(c["tur"] == "metin" for c in comps),
        "gorsel": sum(c["tur"] == "gorsel" for c in comps),
        "basarili": len(ok),
        "basarisiz": len(comps) - len(ok),
        "sinif_dagilimi": dict(Counter(f'{c["tur"]}:{c["sonuc"]["sinif"]}' for c in ok)),
    }


def overall_status(components: list[dict]) -> str:
    """FR-24: hepsi işlendi -> basarili; bir kısmı -> kismi; hiçbiri / hiç bileşen yok -> basarisiz."""
    if not components:
        return "basarisiz"
    ok = sum(c["durum"] == "basarili" for c in components)
    if ok == len(components):
        return "basarili"
    return "kismi" if ok else "basarisiz"


def save_analysis(conn: sqlite3.Connection, user_id: int, analysis: dict) -> int:
    now = parse_iso(analysis["tarih"])
    content_deadline = iso(now + timedelta(hours=settings.content_retention_hours))
    delete_deadline = iso(now + timedelta(days=settings.summary_retention_days))
    cur = conn.execute(
        "INSERT INTO analiz (kullanici_id, tur, tarih, durum, icerik_silinme_tarihi, silinme_tarihi) VALUES (?,?,?,?,?,?)",
        (user_id, analysis["tur"], analysis["tarih"], analysis["durum"], content_deadline, delete_deadline),
    )
    analiz_id = int(cur.lastrowid)
    for comp in analysis["bilesenler"]:
        cur = conn.execute(
            "INSERT INTO bilesen (analiz_id, sayfa_no, sira, tur, durum, hata, icerik) VALUES (?,?,?,?,?,?,?)",
            (
                analiz_id,
                comp.get("sayfa_no"),
                comp["sira"],
                comp["tur"],
                comp["durum"],
                comp.get("hata"),
                json.dumps(comp.get("icerik"), ensure_ascii=False) if comp.get("icerik") else None,
            ),
        )
        comp["bilesen_id"] = int(cur.lastrowid)
        res = comp.get("sonuc")
        if res:
            model_id = get_or_create_model_id(conn, res["model"]["ad"], res["model"]["surum"], comp["tur"])
            conn.execute(
                "INSERT INTO sonuc (bilesen_id, model_id, sinif, skorlar, aciklama_ozeti, aciklama_detay) VALUES (?,?,?,?,?,?)",
                (
                    comp["bilesen_id"],
                    model_id,
                    res["sinif"],
                    json.dumps(res["skorlar"]),
                    res["aciklama_ozeti"],
                    json.dumps(res.get("aciklama"), ensure_ascii=False) if res.get("aciklama") else None,
                ),
            )
    analysis["analiz_id"] = analiz_id
    analysis["icerik_silinme_tarihi"] = content_deadline
    return analiz_id


def _row_to_analysis(conn: sqlite3.Connection, row: sqlite3.Row, user_id: int, with_detail: bool) -> dict:
    comps = []
    q = """
        SELECT b.*, s.sinif, s.skorlar, s.aciklama_ozeti, s.aciklama_detay, m.ad AS model_ad, m.surum AS model_surum
        FROM bilesen b
        LEFT JOIN sonuc s ON s.bilesen_id = b.bilesen_id
        LEFT JOIN model_surumu m ON m.model_id = s.model_id
        WHERE b.analiz_id = ? ORDER BY b.sira
    """
    for b in conn.execute(q, (row["analiz_id"],)):
        sonuc = None
        if b["sinif"] is not None:
            sonuc = {
                "sinif": b["sinif"],
                "skorlar": json.loads(b["skorlar"]),
                "model": {"ad": b["model_ad"], "surum": b["model_surum"]},
                "aciklama_ozeti": b["aciklama_ozeti"],
                "aciklama": json.loads(b["aciklama_detay"]) if (with_detail and b["aciklama_detay"]) else None,
            }
        comps.append(
            {
                "bilesen_id": b["bilesen_id"],
                "sayfa_no": b["sayfa_no"],
                "sira": b["sira"],
                "tur": b["tur"],
                "durum": b["durum"],
                "hata": b["hata"],
                "icerik": json.loads(b["icerik"]) if (with_detail and b["icerik"]) else None,
                "sonuc": sonuc,
            }
        )
    fav = conn.execute(
        "SELECT 1 FROM favori WHERE kullanici_id = ? AND analiz_id = ?", (user_id, row["analiz_id"])
    ).fetchone()
    analysis = {
        "analiz_id": row["analiz_id"],
        "tur": row["tur"],
        "durum": row["durum"],
        "tarih": row["tarih"],
        "icerik_silindi": bool(row["icerik_silindi"]),
        "icerik_silinme_tarihi": row["icerik_silinme_tarihi"],
        "silinme_tarihi": row["silinme_tarihi"],
        "favori": fav is not None,
        "uyarilar": [],
        "bilesenler": comps,
    }
    analysis["ozet"] = build_summary(analysis)
    if analysis["icerik_silindi"]:
        analysis["uyarilar"].append(
            "Ham içerik ve ayrıntılı açıklama 24 saatlik saklama süresi dolduğu için silindi; yalnız özet sonuç gösteriliyor."
        )
    return analysis


def load_analysis(conn: sqlite3.Connection, user_id: int, analiz_id: int, with_detail: bool = True) -> dict | None:
    """Yalnız sahibinin kaydını döndürür; başkasına aitse None (API 404 verir)."""
    row = conn.execute(
        "SELECT * FROM analiz WHERE analiz_id = ? AND kullanici_id = ?", (analiz_id, user_id)
    ).fetchone()
    return _row_to_analysis(conn, row, user_id, with_detail) if row else None


def list_analyses(
    conn: sqlite3.Connection,
    user_id: int,
    tur: str | None = None,
    baslangic: str | None = None,
    bitis: str | None = None,
    only_favorites: bool = False,
    limit: int = 200,
) -> list[dict]:
    sql = "SELECT a.* FROM analiz a"
    params: list = []
    if only_favorites:
        sql += " JOIN favori f ON f.analiz_id = a.analiz_id AND f.kullanici_id = a.kullanici_id"
    sql += " WHERE a.kullanici_id = ?"
    params.append(user_id)
    if tur:
        sql += " AND a.tur = ?"
        params.append(tur)
    if baslangic:  # FR-23: başlangıç ve bitiş tarihi dahil
        sql += " AND a.tarih >= ?"
        params.append(baslangic)
    if bitis:
        sql += " AND a.tarih <= ?"
        params.append(bitis)
    sql += " ORDER BY a.tarih DESC LIMIT ?"
    params.append(limit)
    out = []
    for row in conn.execute(sql, params).fetchall():
        a = _row_to_analysis(conn, row, user_id, with_detail=False)
        a.pop("bilesenler")
        out.append(a)
    return out


def now_iso() -> str:
    return iso(utcnow())
